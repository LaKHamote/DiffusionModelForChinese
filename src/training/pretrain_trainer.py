import math
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader

from src.data.text_corpus import StreamingCharCorpus, collate_windows
from src.diffusion.forward import MaskForwardProcess
from src.diffusion.time import UniformTimeSampler
from src.encoding.vocabulary import ModelVocabulary
from src.models.transformer import TransformerConfig
from src.training.batch import TrainingBatch
from src.training.losses.score_entropy import AbsorbingScoreEntropyLoss
from src.training.pretrain_checkpoint import (
    load_pretrain_checkpoint,
    save_pretrain_checkpoint,
)
from src.training.steps import train_step


class PretrainTrainerError(ValueError):
    pass


@dataclass(frozen=True)
class PretrainTrainerConfig:
    batch_size: int
    max_grad_norm: float | None = 1.0
    noise_seed: int = 42
    log_every: int = 100
    checkpoint_every: int = 1000
    shuffle_buffer_size: int = 10_000
    num_workers: int = 2
    loss_ema_decay: float = 0.99
    amp_dtype: torch.dtype | None = None

    def __post_init__(self) -> None:
        if self.amp_dtype is not None and self.amp_dtype != torch.bfloat16:
            raise PretrainTrainerError(
                "amp_dtype must be None or torch.bfloat16"
            )
        if (
            isinstance(self.batch_size, bool)
            or not isinstance(self.batch_size, int)
            or self.batch_size <= 0
        ):
            raise PretrainTrainerError(
                "batch_size must be a positive integer"
            )

        if self.max_grad_norm is not None:
            if (
                isinstance(self.max_grad_norm, bool)
                or not isinstance(self.max_grad_norm, (int, float))
                or not math.isfinite(self.max_grad_norm)
                or self.max_grad_norm <= 0
            ):
                raise PretrainTrainerError(
                    "max_grad_norm must be finite and positive"
                )

        for name, value in (
            ("noise_seed", self.noise_seed),
            ("log_every", self.log_every),
            ("checkpoint_every", self.checkpoint_every),
            ("shuffle_buffer_size", self.shuffle_buffer_size),
            ("num_workers", self.num_workers),
        ):
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise PretrainTrainerError(
                    f"{name} must be a non-negative integer"
                )

        if not 0 < self.loss_ema_decay < 1:
            raise PretrainTrainerError(
                "loss_ema_decay must satisfy 0 < decay < 1"
            )


@dataclass(frozen=True)
class PretrainStepLog:
    step: int
    tokens_seen: int
    loss: float
    loss_ema: float
    masked_fraction: float
    mean_t: float
    grad_norm: float | None


PretrainStepCallback = Callable[[PretrainStepLog], None]


def run_pretrain_training(
    *,
    model: nn.Module,
    vocabulary: ModelVocabulary,
    model_config: TransformerConfig,
    corpus_path: str | Path,
    optimizer: Optimizer,
    time_sampler: UniformTimeSampler,
    forward_process: MaskForwardProcess,
    loss_fn: AbsorbingScoreEntropyLoss,
    config: PretrainTrainerConfig,
    checkpoint_dir: str | Path,
    max_steps: int | None = None,
    resume_from: str | Path | None = None,
    scheduler: LRScheduler | None = None,
    on_step: PretrainStepCallback | None = None,
) -> int:
    if max_steps is not None and (
        isinstance(max_steps, bool)
        or not isinstance(max_steps, int)
        or max_steps <= 0
    ):
        raise PretrainTrainerError(
            "max_steps must be a positive integer or None"
        )

    device = next(model.parameters()).device
    checkpoint_dir = Path(checkpoint_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    noise_generator = torch.Generator(device=device)
    noise_generator.manual_seed(config.noise_seed)

    step = 0
    tokens_seen = 0
    loss_ema: float | None = None

    if resume_from is not None:
        loaded = load_pretrain_checkpoint(
            resume_from,
            model=model,
            optimizer=optimizer,
            vocabulary=vocabulary,
            noise_generator=noise_generator,
            restore_rng=True,
            map_location=device,
        )
        if loaded.model_config != model_config:
            raise PretrainTrainerError(
                "resume model configuration mismatch"
            )
        step = loaded.step
        tokens_seen = loaded.tokens_seen
        loss_ema = loaded.loss_ema

    if max_steps is not None and step >= max_steps:
        return step

    dataset = StreamingCharCorpus(
        corpus_path,
        vocabulary=vocabulary,
        window_len=model_config.max_len,
        shuffle_buffer_size=config.shuffle_buffer_size,
        seed=config.noise_seed,
    )

    def checkpoint(tag: str) -> None:
        save_pretrain_checkpoint(
            checkpoint_dir / tag,
            model=model,
            optimizer=optimizer,
            vocabulary=vocabulary,
            model_config=model_config,
            step=step,
            tokens_seen=tokens_seen,
            loss_ema=loss_ema,
            noise_generator=noise_generator,
        )

    epoch = 0

    while max_steps is None or step < max_steps:
        dataset.set_epoch(epoch) # reshuffle data
        loader = DataLoader(
            dataset,
            batch_size=config.batch_size,
            collate_fn=collate_windows,
            num_workers=config.num_workers,
        )

        for raw_batch in loader:
            batch = TrainingBatch(
                x0=raw_batch.x0.to(device),
                attention_mask=raw_batch.attention_mask.to(device),
            )

            result = train_step(
                model=model,
                batch=batch,
                optimizer=optimizer,
                time_sampler=time_sampler,
                forward_process=forward_process,
                loss_fn=loss_fn,
                generator=noise_generator,
                max_grad_norm=config.max_grad_norm,
                autocast_dtype=config.amp_dtype,
            )

            if scheduler is not None:
                scheduler.step()

            step += 1
            tokens_seen += batch.x0.numel()
            loss_ema = (
                result.loss
                if loss_ema is None
                else (
                    config.loss_ema_decay * loss_ema
                    + (1 - config.loss_ema_decay) * result.loss
                )
            )

            if on_step is not None and step % config.log_every == 0:
                on_step(
                    PretrainStepLog(
                        step=step,
                        tokens_seen=tokens_seen,
                        loss=result.loss,
                        loss_ema=loss_ema,
                        masked_fraction=result.masked_fraction,
                        mean_t=result.mean_t,
                        grad_norm=result.grad_norm,
                    )
                )

            if step % config.checkpoint_every == 0:
                checkpoint(f"step_{step}.pt")
                checkpoint("latest.pt")

            if max_steps is not None and step >= max_steps:
                break

        epoch += 1

    checkpoint("latest.pt")
    return step
