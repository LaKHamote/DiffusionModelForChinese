import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from src.diffusion.forward import MaskForwardProcess
from src.encoding.candidates import clean_candidate_ids
from src.encoding.vocabulary import ModelVocabulary
from src.evaluation.metrics import (
    MetricError,
    sequence_signature,
)


class ReconstructionError(ValueError):
    pass


@dataclass(frozen=True)
class ReconstructionConfig:
    times: tuple[float, ...] = (
        0.2,
        0.5,
        0.8,
    )
    seed: int = 42

    def __post_init__(self) -> None:
        if not self.times:
            raise ReconstructionError(
                "reconstruction times cannot be empty"
            )

        for time in self.times:
            if (
                isinstance(time, bool)
                or not isinstance(time, (int, float))
                or not math.isfinite(time)
                or not 0 < time < 1
            ):
                raise ReconstructionError(
                    "reconstruction times must satisfy 0 < t < 1"
                )

        if len(self.times) != len(set(self.times)):
            raise ReconstructionError(
                "reconstruction times cannot contain duplicates"
            )

        if (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
            or self.seed < 0
        ):
            raise ReconstructionError(
                "seed must be a non-negative integer"
            )


@dataclass(frozen=True)
class ReconstructionLevelResult:
    time: float
    masked_fraction: float
    masked_token_accuracy: float | None
    exact_sequence_accuracy: float
    structural_accuracy: float
    structural_validity: float


@dataclass(frozen=True)
class ReconstructionResult:
    levels: tuple[
        ReconstructionLevelResult,
        ...
    ]


@torch.no_grad()
def evaluate_reconstruction(
    *,
    model: nn.Module,
    x0: Tensor,
    attention_mask: Tensor,
    vocabulary: ModelVocabulary,
    forward_process: MaskForwardProcess,
    config: ReconstructionConfig = ReconstructionConfig(),
) -> ReconstructionResult:
    _validate_inputs(
        x0=x0,
        attention_mask=attention_mask,
        vocabulary=vocabulary,
    )

    device = x0.device

    candidate_ids = torch.tensor(
        clean_candidate_ids(vocabulary),
        dtype=torch.long,
        device=device,
    )

    levels = []

    was_training = model.training
    model.eval()

    try:
        for index, time in enumerate(
            config.times
        ):
            t = torch.full(
                (x0.shape[0],),
                float(time),
                dtype=torch.float32,
                device=device,
            )

            generator = torch.Generator(
                device=device
            )
            generator.manual_seed(
                config.seed + index
            )

            noisy = forward_process.sample(
                x0,
                t,
                generator=generator,
            )

            log_scores = model(
                noisy.x_t,
                t,
            )

            if log_scores.shape != (
                *x0.shape,
                len(vocabulary),
            ):
                raise ReconstructionError(
                    "model returned invalid log_scores shape"
                )

            if not torch.all(
                torch.isfinite(log_scores)
            ):
                raise ReconstructionError(
                    "model returned non-finite log_scores"
                )

            candidate_scores = (
                log_scores.index_select(
                    dim=-1,
                    index=candidate_ids,
                )
            )

            predicted_candidate = (
                candidate_scores.argmax(
                    dim=-1
                )
            )

            predicted_ids = candidate_ids[
                predicted_candidate
            ]

            reconstructed = torch.where(
                noisy.masked_positions,
                predicted_ids,
                x0,
            )

            levels.append(
                _measure_level(
                    time=float(time),
                    x0=x0,
                    reconstructed=reconstructed,
                    masked_positions=noisy.masked_positions,
                    attention_mask=attention_mask,
                    vocabulary=vocabulary,
                )
            )

    finally:
        model.train(
            was_training
        )

    return ReconstructionResult(
        levels=tuple(levels)
    )


def _measure_level(
    *,
    time: float,
    x0: Tensor,
    reconstructed: Tensor,
    masked_positions: Tensor,
    attention_mask: Tensor,
    vocabulary: ModelVocabulary,
) -> ReconstructionLevelResult:
    active_count = int(
        attention_mask.sum().item()
    )

    masked_count = int(
        masked_positions.sum().item()
    )

    masked_correct = int(
        (
            (x0 == reconstructed)
            & masked_positions
        )
        .sum()
        .item()
    )

    masked_token_accuracy = (
        masked_correct / masked_count
        if masked_count
        else None
    )

    exact_rows = (
        (
            (x0 == reconstructed)
            | ~attention_mask
        )
        .all(dim=1)
    )

    exact_count = int(
        exact_rows.sum().item()
    )

    valid_count = 0
    structural_count = 0

    for row in range(x0.shape[0]):
        active = attention_mask[row]

        reference_tokens = vocabulary.decode(
            x0[row][active].tolist()
        )

        predicted_tokens = vocabulary.decode(
            reconstructed[row][active].tolist()
        )

        try:
            reference_signature = sequence_signature(
                reference_tokens
            )
        except MetricError as error:
            raise ReconstructionError(
                f"invalid reference row {row}: {error}"
            ) from error

        try:
            predicted_signature = sequence_signature(
                predicted_tokens
            )
        except MetricError:
            continue

        valid_count += 1

        if (
            predicted_signature
            == reference_signature
        ):
            structural_count += 1

    batch_size = x0.shape[0]

    return ReconstructionLevelResult(
        time=time,
        masked_fraction=(
            masked_count
            / active_count
        ),
        masked_token_accuracy=masked_token_accuracy,
        exact_sequence_accuracy=(
            exact_count
            / batch_size
        ),
        structural_accuracy=(
            structural_count
            / batch_size
        ),
        structural_validity=(
            valid_count
            / batch_size
        ),
    )


def _validate_inputs(
    *,
    x0: Tensor,
    attention_mask: Tensor,
    vocabulary: ModelVocabulary,
) -> None:
    if (
        not isinstance(x0, Tensor)
        or x0.dtype != torch.long
        or x0.ndim != 2
    ):
        raise ReconstructionError(
            "x0 must be a [batch, sequence] torch.long tensor"
        )

    if (
        not isinstance(attention_mask, Tensor)
        or attention_mask.dtype != torch.bool
        or attention_mask.shape != x0.shape
    ):
        raise ReconstructionError(
            "attention_mask must be boolean "
            "with the same shape as x0"
        )

    if x0.shape[0] == 0:
        raise ReconstructionError(
            "batch cannot be empty"
        )

    if torch.any(
        (x0 < 0)
        | (x0 >= len(vocabulary))
    ):
        raise ReconstructionError(
            "x0 contains invalid vocabulary ids"
        )

    expected_attention = (
        x0 != vocabulary.pad_id
    )

    if not torch.equal(
        attention_mask,
        expected_attention,
    ):
        raise ReconstructionError(
            "attention_mask is inconsistent with PAD"
        )
