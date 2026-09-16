import random
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
from torch import nn
from torch.optim import Optimizer

from src.encoding.fingerprint import vocabulary_fingerprint
from src.encoding.vocabulary import ModelVocabulary
from src.models.transformer import TransformerConfig

PRETRAIN_CHECKPOINT_VERSION = 1


class PretrainCheckpointError(ValueError):
    pass


@dataclass(frozen=True)
class LoadedPretrainCheckpoint:
    step: int
    tokens_seen: int
    loss_ema: float | None
    model_config: TransformerConfig
    vocabulary_fingerprint: str


def save_pretrain_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: Optimizer,
    vocabulary: ModelVocabulary,
    model_config: TransformerConfig,
    step: int,
    tokens_seen: int,
    loss_ema: float | None,
    noise_generator: torch.Generator,
) -> None:
    path = Path(path)

    if step < 0:
        raise PretrainCheckpointError(
            "step must be non-negative"
        )
    if tokens_seen < 0:
        raise PretrainCheckpointError(
            "tokens_seen must be non-negative"
        )

    path.parent.mkdir(parents=True, exist_ok=True)

    payload = {
        "checkpoint_version": PRETRAIN_CHECKPOINT_VERSION,
        "step": step,
        "tokens_seen": tokens_seen,
        "loss_ema": loss_ema,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "model_config": asdict(model_config),
        "vocabulary": {
            "operators": vocabulary.operators,
            "morphemes": vocabulary.morphemes,
            "tokens": vocabulary.tokens,
            "fingerprint": vocabulary_fingerprint(vocabulary),
        },
        "rng": {
            "python": random.getstate(),
            "torch": torch.get_rng_state(),
            "cuda": (
                torch.cuda.get_rng_state_all()
                if torch.cuda.is_available()
                else None
            ),
            "noise_generator": noise_generator.get_state(),
        },
    }

    temporary = path.with_name(f".{path.name}.tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_pretrain_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: Optimizer | None = None,
    vocabulary: ModelVocabulary | None = None,
    noise_generator: torch.Generator | None = None,
    restore_rng: bool = True,
    map_location: str | torch.device = "cpu",
) -> LoadedPretrainCheckpoint:
    path = Path(path)
    if not path.is_file():
        raise PretrainCheckpointError(
            f"checkpoint does not exist: {path}"
        )

    payload = torch.load(
        path, map_location=map_location, weights_only=False
    )

    if not isinstance(payload, dict):
        raise PretrainCheckpointError("invalid checkpoint payload")

    if payload.get("checkpoint_version") != PRETRAIN_CHECKPOINT_VERSION:
        raise PretrainCheckpointError(
            "unsupported checkpoint version "
            f"{payload.get('checkpoint_version')!r}"
        )

    vocabulary_data = payload["vocabulary"]
    checkpoint_fingerprint = vocabulary_data["fingerprint"]

    if vocabulary is not None:
        current_fingerprint = vocabulary_fingerprint(vocabulary)
        if current_fingerprint != checkpoint_fingerprint:
            raise PretrainCheckpointError(
                "checkpoint vocabulary does not match "
                "the current vocabulary"
            )
        if tuple(vocabulary.tokens) != tuple(vocabulary_data["tokens"]):
            raise PretrainCheckpointError(
                "checkpoint token ordering does not match"
            )

    model.load_state_dict(payload["model_state"])

    if optimizer is not None:
        optimizer.load_state_dict(payload["optimizer_state"])

    if restore_rng:
        rng = payload["rng"]
        random.setstate(rng["python"])
        torch.set_rng_state(rng["torch"])
        if rng["cuda"] is not None and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng["cuda"])
        if noise_generator is not None:
            noise_generator.set_state(rng["noise_generator"])

    return LoadedPretrainCheckpoint(
        step=payload["step"],
        tokens_seen=payload["tokens_seen"],
        loss_ema=payload["loss_ema"],
        model_config=TransformerConfig(**payload["model_config"]),
        vocabulary_fingerprint=checkpoint_fingerprint,
    )
