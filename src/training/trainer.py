import math
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from src.data.records import GoldExample
from src.diffusion.forward import MaskForwardProcess
from src.diffusion.time import UniformTimeSampler
from src.encoding.vocabulary import ModelVocabulary
from src.training.batch import build_training_batch
from src.training.losses.score_entropy import AbsorbingScoreEntropyLoss
from src.training.steps import (
    EvaluationNoiseConfig,
    eval_step,
    train_step,
)


class TrainerError(ValueError):
    pass


@dataclass(frozen=True)
class TrainerConfig:
    epochs: int
    batch_size: int
    max_len: int
    shuffle_seed: int = 42
    noise_seed: int = 42
    max_grad_norm: float | None = 1.0

    def __post_init__(self) -> None:
        for name, value in (
            ("epochs", self.epochs),
            ("batch_size", self.batch_size),
            ("max_len", self.max_len),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
            ):
                raise TrainerError(
                    f"{name} must be a positive integer"
                )

        for name, value in (
            ("shuffle_seed", self.shuffle_seed),
            ("noise_seed", self.noise_seed),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 0
            ):
                raise TrainerError(
                    f"{name} must be a non-negative integer"
                )

        if self.max_grad_norm is not None:
            if (
                isinstance(self.max_grad_norm, bool)
                or not isinstance(
                    self.max_grad_norm,
                    (int, float),
                )
                or not math.isfinite(
                    self.max_grad_norm
                )
                or self.max_grad_norm <= 0
            ):
                raise TrainerError(
                    "max_grad_norm must be finite and positive"
                )


@dataclass(frozen=True)
class EpochMetrics:
    epoch: int
    train_loss: float
    valid_loss: float
    train_masked_fraction: float
    valid_masked_fraction: float
    valid_losses_by_time: tuple[
        tuple[float, float],
        ...
    ]
    learning_rate: float


@dataclass(frozen=True)
class TrainingHistory:
    epochs: tuple[EpochMetrics, ...]
    best_epoch: int
    best_valid_loss: float


EpochEndCallback = Callable[
    [TrainingHistory],
    None,
]


def fit(
    *,
    model: nn.Module,
    vocabulary: ModelVocabulary,
    train_examples: Sequence[GoldExample],
    valid_examples: Sequence[GoldExample],
    optimizer: Optimizer,
    time_sampler: UniformTimeSampler,
    forward_process: MaskForwardProcess,
    loss_fn: AbsorbingScoreEntropyLoss,
    config: TrainerConfig,
    evaluation_config: EvaluationNoiseConfig,
    scheduler: LRScheduler | None = None,
    noise_generator: torch.Generator | None = None,
    initial_history: TrainingHistory | None = None,
    on_epoch_end: EpochEndCallback | None = None,
) -> TrainingHistory:
    if not train_examples:
        raise TrainerError(
            "train_examples cannot be empty"
        )

    if not valid_examples:
        raise TrainerError(
            "valid_examples cannot be empty"
        )

    device = _model_device(model)

    if noise_generator is None:
        noise_generator = torch.Generator(
            device=device
        )
        noise_generator.manual_seed(
            config.noise_seed
        )
    else:
        _validate_generator_device(
            noise_generator,
            device=device,
        )

    (
        epoch_metrics,
        best_epoch,
        best_valid_loss,
        start_epoch,
    ) = _resume_state(
        initial_history=initial_history,
        target_epochs=config.epochs,
    )

    if start_epoch > config.epochs:
        return TrainingHistory(
            epochs=tuple(epoch_metrics),
            best_epoch=best_epoch,
            best_valid_loss=best_valid_loss,
        )

    for epoch in range(
        start_epoch,
        config.epochs + 1,
    ):
        shuffled_train = _shuffle_examples(
            train_examples,
            seed=(
                config.shuffle_seed
                + epoch
                - 1
            ),
        )

        train_loss_sum = 0.0
        train_examples_seen = 0
        train_masked_sum = 0.0
        train_active_tokens = 0

        for examples in _batches(
            shuffled_train,
            config.batch_size,
        ):
            batch = build_training_batch(
                examples,
                vocabulary=vocabulary,
                max_len=config.max_len,
                device=device,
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
            )

            batch_size = len(examples)

            active_tokens = int(
                batch.attention_mask
                .sum()
                .item()
            )

            train_loss_sum += (
                result.loss
                * batch_size
            )

            train_examples_seen += batch_size

            train_masked_sum += (
                result.masked_fraction
                * active_tokens
            )

            train_active_tokens += (
                active_tokens
            )

            if scheduler is not None:
                scheduler.step()

        (
            valid_loss,
            valid_masked_fraction,
            valid_losses_by_time,
        ) = _evaluate_epoch(
            model=model,
            vocabulary=vocabulary,
            examples=valid_examples,
            forward_process=forward_process,
            loss_fn=loss_fn,
            trainer_config=config,
            evaluation_config=evaluation_config,
            device=device,
        )

        metrics = EpochMetrics(
            epoch=epoch,
            train_loss=(
                train_loss_sum
                / train_examples_seen
            ),
            valid_loss=valid_loss,
            train_masked_fraction=(
                train_masked_sum
                / train_active_tokens
            ),
            valid_masked_fraction=(
                valid_masked_fraction
            ),
            valid_losses_by_time=(
                valid_losses_by_time
            ),
            learning_rate=_learning_rate(
                optimizer
            ),
        )

        epoch_metrics.append(
            metrics
        )

        if valid_loss < best_valid_loss:
            best_valid_loss = valid_loss
            best_epoch = epoch

        history = TrainingHistory(
            epochs=tuple(epoch_metrics),
            best_epoch=best_epoch,
            best_valid_loss=best_valid_loss,
        )

        if on_epoch_end is not None:
            on_epoch_end(history)

    return TrainingHistory(
        epochs=tuple(epoch_metrics),
        best_epoch=best_epoch,
        best_valid_loss=best_valid_loss,
    )


def total_optimizer_steps(
    *,
    example_count: int,
    config: TrainerConfig,
) -> int:
    if (
        isinstance(example_count, bool)
        or not isinstance(example_count, int)
        or example_count <= 0
    ):
        raise TrainerError(
            "example_count must be a positive integer"
        )

    return (
        math.ceil(
            example_count
            / config.batch_size
        )
        * config.epochs
    )


def _resume_state(
    *,
    initial_history: TrainingHistory | None,
    target_epochs: int,
) -> tuple[
    list[EpochMetrics],
    int,
    float,
    int,
]:
    if initial_history is None:
        return (
            [],
            0,
            math.inf,
            1,
        )

    _validate_history(
        initial_history
    )

    last_epoch = (
        initial_history
        .epochs[-1]
        .epoch
    )

    if last_epoch > target_epochs:
        raise TrainerError(
            f"checkpoint is already at epoch "
            f"{last_epoch}, but target epochs "
            f"is {target_epochs}"
        )

    return (
        list(initial_history.epochs),
        initial_history.best_epoch,
        initial_history.best_valid_loss,
        last_epoch + 1,
    )


def _validate_history(
    history: TrainingHistory,
) -> None:
    if not history.epochs:
        raise TrainerError(
            "initial_history cannot be empty"
        )

    observed_epochs = tuple(
        metrics.epoch
        for metrics in history.epochs
    )

    expected_epochs = tuple(
        range(
            1,
            len(history.epochs) + 1,
        )
    )

    if observed_epochs != expected_epochs:
        raise TrainerError(
            "initial_history epochs must be "
            "contiguous and start at 1"
        )

    best = min(
        history.epochs,
        key=lambda metrics: (
            metrics.valid_loss,
            metrics.epoch,
        ),
    )

    if history.best_epoch != best.epoch:
        raise TrainerError(
            "initial_history best_epoch is inconsistent"
        )

    if not math.isclose(
        history.best_valid_loss,
        best.valid_loss,
        rel_tol=1e-12,
        abs_tol=1e-12,
    ):
        raise TrainerError(
            "initial_history best_valid_loss "
            "is inconsistent"
        )


def _evaluate_epoch(
    *,
    model: nn.Module,
    vocabulary: ModelVocabulary,
    examples: Sequence[GoldExample],
    forward_process: MaskForwardProcess,
    loss_fn: AbsorbingScoreEntropyLoss,
    trainer_config: TrainerConfig,
    evaluation_config: EvaluationNoiseConfig,
    device: torch.device,
) -> tuple[
    float,
    float,
    tuple[tuple[float, float], ...],
]:
    loss_sum = 0.0
    examples_seen = 0
    masked_sum = 0.0
    active_tokens = 0

    losses_by_time = {
        time: 0.0
        for time in evaluation_config.times
    }

    for batch_index, batch_examples in enumerate(
        _batches(
            examples,
            trainer_config.batch_size,
        )
    ):
        batch = build_training_batch(
            batch_examples,
            vocabulary=vocabulary,
            max_len=trainer_config.max_len,
            device=device,
        )

        batch_config = EvaluationNoiseConfig(
            times=evaluation_config.times,
            seed=(
                evaluation_config.seed
                + batch_index
                * len(
                    evaluation_config.times
                )
            ),
        )

        result = eval_step(
            model=model,
            batch=batch,
            forward_process=forward_process,
            loss_fn=loss_fn,
            config=batch_config,
        )

        batch_size = len(
            batch_examples
        )

        current_active_tokens = int(
            batch.attention_mask
            .sum()
            .item()
        )

        loss_sum += (
            result.loss
            * batch_size
        )

        examples_seen += batch_size

        masked_sum += (
            result.masked_fraction
            * current_active_tokens
        )

        active_tokens += (
            current_active_tokens
        )

        for time, loss in (
            result.losses_by_time
        ):
            losses_by_time[time] += (
                loss
                * batch_size
            )

    return (
        loss_sum / examples_seen,
        masked_sum / active_tokens,
        tuple(
            (
                time,
                losses_by_time[time]
                / examples_seen,
            )
            for time in evaluation_config.times
        ),
    )


def _shuffle_examples(
    examples: Sequence[GoldExample],
    *,
    seed: int,
) -> tuple[GoldExample, ...]:
    shuffled = list(examples)

    random.Random(seed).shuffle(
        shuffled
    )

    return tuple(shuffled)


def _batches(
    examples: Sequence[GoldExample],
    batch_size: int,
):
    for start in range(
        0,
        len(examples),
        batch_size,
    ):
        yield tuple(
            examples[
                start:
                start + batch_size
            ]
        )


def _model_device(
    model: nn.Module,
) -> torch.device:
    try:
        parameter = next(
            model.parameters()
        )
    except StopIteration as error:
        raise TrainerError(
            "model has no parameters"
        ) from error

    return parameter.device


def _validate_generator_device(
    generator: torch.Generator,
    *,
    device: torch.device,
) -> None:
    generator_device = torch.device(
        generator.device
    )

    model_device = torch.device(
        device
    )

    if generator_device.type != model_device.type:
        raise TrainerError(
            "noise generator must use "
            "the same device type as the model"
        )

    if model_device.type != "cuda":
        return

    generator_index = (
        generator_device.index
        if generator_device.index is not None
        else torch.cuda.current_device()
    )

    model_index = (
        model_device.index
        if model_device.index is not None
        else torch.cuda.current_device()
    )

    if generator_index != model_index:
        raise TrainerError(
            "noise generator must use "
            "the same CUDA device as the model"
        )

def _learning_rate(
    optimizer: Optimizer,
) -> float:
    if not optimizer.param_groups:
        raise TrainerError(
            "optimizer has no parameter groups"
        )

    return float(
        optimizer.param_groups[0]["lr"]
    )
