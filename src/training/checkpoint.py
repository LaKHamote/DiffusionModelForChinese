import math
import random
from dataclasses import (
    asdict,
    dataclass,
)
from pathlib import Path

import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from src.encoding.fingerprint import (
    vocabulary_fingerprint,
)
from src.encoding.vocabulary import ModelVocabulary
from src.models.transformer import TransformerConfig
from src.training.steps import EvaluationNoiseConfig
from src.training.trainer import (
    EpochMetrics,
    TrainerConfig,
    TrainingHistory,
)


CHECKPOINT_VERSION = 1


class CheckpointError(ValueError):
    pass


@dataclass(frozen=True)
class LoadedCheckpoint:
    epoch: int
    history: TrainingHistory
    model_config: TransformerConfig
    trainer_config: TrainerConfig
    evaluation_config: EvaluationNoiseConfig
    time_epsilon: float
    vocabulary_fingerprint: str


def save_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: Optimizer,
    scheduler: LRScheduler | None,
    vocabulary: ModelVocabulary,
    history: TrainingHistory,
    model_config: TransformerConfig,
    trainer_config: TrainerConfig,
    evaluation_config: EvaluationNoiseConfig,
    time_epsilon: float,
    noise_generator: torch.Generator,
) -> None:
    path = Path(path)

    if not history.epochs:
        raise CheckpointError("cannot checkpoint empty training history")

    if (
        isinstance(time_epsilon, bool)
        or not isinstance(
            time_epsilon,
            (int, float),
        )
        or not math.isfinite(time_epsilon)
        or not 0 < time_epsilon < 0.5
    ):
        raise CheckpointError("time_epsilon must satisfy 0 < epsilon < 0.5")

    if not isinstance(
        noise_generator,
        torch.Generator,
    ):
        raise CheckpointError("noise_generator must be a torch.Generator")

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    payload = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "epoch": history.epochs[-1].epoch,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": (scheduler.state_dict() if scheduler is not None else None),
        "history": _serialize_history(history),
        "model_config": asdict(model_config),
        "trainer_config": asdict(trainer_config),
        "evaluation_config": asdict(evaluation_config),
        "time_epsilon": float(time_epsilon),
        "vocabulary": {
            "domain": vocabulary.domain.value,
            "operators": vocabulary.operators,
            "direction_markers": vocabulary.direction_markers,
            "delimiters": vocabulary.delimiters,
            "content_tokens": vocabulary.content_tokens,
            # Kept for compatibility with the original
            # SWWC checkpoint schema.
            "morphemes": vocabulary.morphemes,
            "tokens": vocabulary.tokens,
            "fingerprint": vocabulary_fingerprint(vocabulary),
        },
        "rng": {
            "python": random.getstate(),
            "torch": torch.get_rng_state(),
            "cuda": (torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None),
            "noise_generator": (noise_generator.get_state()),
        },
    }

    temporary = path.with_name(f".{path.name}.tmp")

    torch.save(
        payload,
        temporary,
    )

    temporary.replace(path)


def load_checkpoint(
    path: str | Path,
    *,
    model: nn.Module,
    optimizer: Optimizer | None = None,
    scheduler: LRScheduler | None = None,
    vocabulary: ModelVocabulary | None = None,
    noise_generator: torch.Generator | None = None,
    restore_training_state: bool = True,
    restore_rng: bool = True,
    map_location: str | torch.device = "cpu",
) -> LoadedCheckpoint:
    path = Path(path)

    if not path.is_file():
        raise CheckpointError(f"checkpoint does not exist: {path}")

    payload = torch.load(
        path,
        map_location=map_location,
        weights_only=False,
    )

    if not isinstance(payload, dict):
        raise CheckpointError("invalid checkpoint payload")

    version = payload.get("checkpoint_version")

    if version != CHECKPOINT_VERSION:
        raise CheckpointError(f"unsupported checkpoint version {version!r}")

    vocabulary_data = payload["vocabulary"]

    checkpoint_fingerprint = vocabulary_data["fingerprint"]

    if vocabulary is not None:
        current_fingerprint = vocabulary_fingerprint(vocabulary)

        if current_fingerprint != checkpoint_fingerprint:
            raise CheckpointError("checkpoint vocabulary does not match the current vocabulary")

        if tuple(vocabulary.tokens) != tuple(vocabulary_data["tokens"]):
            raise CheckpointError("checkpoint token ordering does not match the current vocabulary")

    model_config = TransformerConfig(**payload["model_config"])

    if hasattr(model, "config"):
        current_config = getattr(
            model,
            "config",
        )

        if (
            isinstance(
                current_config,
                TransformerConfig,
            )
            and current_config != model_config
        ):
            raise CheckpointError("checkpoint model configuration does not match the current model")

    model.load_state_dict(
        payload["model_state"],
        strict=True,
    )

    if restore_training_state:
        if optimizer is not None:
            optimizer.load_state_dict(
                payload["optimizer_state"]
            )

        checkpoint_scheduler = payload[
            "scheduler_state"
        ]

        if scheduler is not None:
            if checkpoint_scheduler is None:
                raise CheckpointError(
                    "current run has a scheduler but "
                    "checkpoint does not"
                )

            scheduler.load_state_dict(
                checkpoint_scheduler
            )

        elif checkpoint_scheduler is not None:
            raise CheckpointError(
                "checkpoint contains scheduler state "
                "but no scheduler was provided"
            )

    if restore_rng:
        _restore_rng(
            payload["rng"],
            noise_generator=noise_generator,
        )

    history = _deserialize_history(payload["history"])

    epoch = payload["epoch"]

    if (
        not isinstance(epoch, int)
        or epoch <= 0
        or not history.epochs
        or history.epochs[-1].epoch != epoch
    ):
        raise CheckpointError("checkpoint epoch is inconsistent with training history")

    evaluation_data = dict(payload["evaluation_config"])

    evaluation_data["times"] = tuple(evaluation_data["times"])

    return LoadedCheckpoint(
        epoch=epoch,
        history=history,
        model_config=model_config,
        trainer_config=TrainerConfig(**payload["trainer_config"]),
        evaluation_config=EvaluationNoiseConfig(**evaluation_data),
        time_epsilon=float(payload["time_epsilon"]),
        vocabulary_fingerprint=(checkpoint_fingerprint),
    )


def checkpoint_vocabulary(
    path: str | Path,
    *,
    map_location: str | torch.device = "cpu",
) -> ModelVocabulary:
    payload = torch.load(
        Path(path),
        map_location=map_location,
        weights_only=False,
    )

    if not isinstance(payload, dict) or payload.get("checkpoint_version") != CHECKPOINT_VERSION:
        raise CheckpointError("invalid or unsupported checkpoint")

    data = payload["vocabulary"]

    if not isinstance(
        data,
        dict,
    ):
        raise CheckpointError(
            "invalid checkpoint vocabulary"
        )

    # Checkpoints created before domain-aware vocabularies
    # did not store a domain. They are SWWC by definition.
    domain = data.get(
        "domain",
        "swwc",
    )

    if "content_tokens" in data:
        content_tokens = tuple(
            data["content_tokens"]
        )
    elif "morphemes" in data:
        content_tokens = tuple(
            data["morphemes"]
        )
    else:
        raise CheckpointError(
            "checkpoint vocabulary has no "
            "content token inventory"
        )

    direction_data = data.get(
        "direction_markers"
    )

    delimiter_data = data.get(
        "delimiters"
    )

    direction_markers = (
        None
        if direction_data is None
        else tuple(direction_data)
    )

    delimiters = (
        None
        if delimiter_data is None
        else tuple(delimiter_data)
    )

    try:
        vocabulary = ModelVocabulary(
            domain=domain,
            content_tokens=content_tokens,
            operators=tuple(
                data["operators"]
            ),
            direction_markers=direction_markers,
            delimiters=delimiters,
        )
    except (
        KeyError,
        TypeError,
        ValueError,
    ) as error:
        raise CheckpointError(
            "cannot reconstruct checkpoint vocabulary"
        ) from error

    if tuple(
        vocabulary.tokens
    ) != tuple(
        data["tokens"]
    ):
        raise CheckpointError(
            "checkpoint vocabulary token ordering "
            "is corrupted"
        )

    if (
        vocabulary_fingerprint(
            vocabulary
        )
        != data["fingerprint"]
    ):
        raise CheckpointError(
            "checkpoint vocabulary fingerprint "
            "is corrupted"
        )

    return vocabulary


def _serialize_history(
    history: TrainingHistory,
) -> dict:
    return {
        "epochs": [asdict(epoch) for epoch in history.epochs],
        "best_epoch": history.best_epoch,
        "best_valid_loss": (history.best_valid_loss),
    }


def _deserialize_history(
    data: dict,
) -> TrainingHistory:
    epochs = tuple(
        EpochMetrics(
            epoch=item["epoch"],
            train_loss=item["train_loss"],
            valid_loss=item["valid_loss"],
            train_masked_fraction=item["train_masked_fraction"],
            valid_masked_fraction=item["valid_masked_fraction"],
            valid_losses_by_time=tuple(tuple(pair) for pair in item["valid_losses_by_time"]),
            learning_rate=item["learning_rate"],
        )
        for item in data["epochs"]
    )

    return TrainingHistory(
        epochs=epochs,
        best_epoch=data["best_epoch"],
        best_valid_loss=data["best_valid_loss"],
    )


def _restore_rng(
    data: dict,
    *,
    noise_generator: torch.Generator | None,
) -> None:
    random.setstate(data["python"])

    torch.set_rng_state(data["torch"].cpu())

    cuda_states = data["cuda"]

    if cuda_states is not None:
        if not torch.cuda.is_available():
            raise CheckpointError("checkpoint contains CUDA RNG state but CUDA is unavailable")

        if len(cuda_states) != torch.cuda.device_count():
            raise CheckpointError("CUDA device count differs from checkpoint")

        torch.cuda.set_rng_state_all([state.cpu() for state in cuda_states])

    if noise_generator is not None:
        noise_generator.set_state(data["noise_generator"].cpu())
