from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor
from torch.nn.functional import cosine_similarity

from src.evaluation.metrics import (
    sequence_exact_match,
)
from src.evaluation.structure_analysis import (
    analyze_structure,
)


class ProtocolMetricError(ValueError):
    pass


@dataclass(frozen=True)
class ProtocolRate:
    correct: int
    total: int

    def __post_init__(self) -> None:
        if self.total <= 0:
            raise ProtocolMetricError(
                "metric total must be positive"
            )

        if (
            self.correct < 0
            or self.correct > self.total
        ):
            raise ProtocolMetricError(
                "metric correct count is invalid"
            )

    @property
    def rate(self) -> float:
        return self.correct / self.total


@dataclass(frozen=True)
class ProtocolSimilarity:
    mean_cosine: float
    total: int

    def __post_init__(self) -> None:
        if self.total <= 0:
            raise ProtocolMetricError(
                "similarity total must be positive"
            )

        if not -1.0 <= self.mean_cosine <= 1.0:
            raise ProtocolMetricError(
                "mean cosine must be in [-1, 1]"
            )


def structural_accuracy(
    predictions: Sequence[
        Sequence[str]
    ],
    references: Sequence[
        Sequence[str]
    ],
) -> ProtocolRate:
    _validate_paired(
        predictions,
        references,
    )

    correct = sum(
        sequence_exact_match(
            reference,
            prediction,
        )
        for prediction, reference
        in zip(
            predictions,
            references,
            strict=True,
        )
    )

    return ProtocolRate(
        correct=correct,
        total=len(predictions),
    )


def structural_generalization(
    predictions: Sequence[
        Sequence[str]
    ],
    references: Sequence[
        Sequence[str]
    ],
    is_novel: Sequence[bool],
) -> ProtocolRate:
    _validate_paired(
        predictions,
        references,
    )

    if len(is_novel) != len(
        predictions
    ):
        raise ProtocolMetricError(
            "is_novel must have the same "
            "length as predictions"
        )

    novel_indices = tuple(
        index
        for index, novel
        in enumerate(
            is_novel
        )
        if novel
    )

    if not novel_indices:
        raise ProtocolMetricError(
            "structural generalization is "
            "undefined without novel examples"
        )

    return structural_accuracy(
        tuple(
            predictions[index]
            for index
            in novel_indices
        ),
        tuple(
            references[index]
            for index
            in novel_indices
        ),
    )


def trap_detection_rate(
    correct_detections: Sequence[bool],
) -> ProtocolRate:
    if not correct_detections:
        raise ProtocolMetricError(
            "trap detections cannot be empty"
        )

    if not all(
        isinstance(
            detected,
            bool,
        )
        for detected
        in correct_detections
    ):
        raise ProtocolMetricError(
            "trap detections must be boolean"
        )

    return ProtocolRate(
        correct=sum(
            correct_detections
        ),
        total=len(
            correct_detections
        ),
    )


def structural_validity_rate(
    predictions: Sequence[
        Sequence[str]
    ],
) -> ProtocolRate:
    if not predictions:
        raise ProtocolMetricError(
            "predictions cannot be empty"
        )

    correct = 0

    for prediction in predictions:
        analysis = analyze_structure(
            tuple(
                prediction
            )
        )

        correct += int(
            analysis.canonical_valid
        )

    return ProtocolRate(
        correct=correct,
        total=len(predictions),
    )


def semantic_similarity(
    generated_embeddings: Tensor,
    target_embeddings: Tensor,
) -> ProtocolSimilarity:
    _validate_embeddings(
        generated_embeddings,
        target_embeddings,
    )

    similarities = cosine_similarity(
        generated_embeddings,
        target_embeddings,
        dim=-1,
    )

    if not torch.all(
        torch.isfinite(
            similarities
        )
    ):
        raise ProtocolMetricError(
            "cosine similarity is non-finite"
        )

    return ProtocolSimilarity(
        mean_cosine=float(
            similarities.mean().item()
        ),
        total=generated_embeddings.shape[0],
    )


def _validate_paired(
    predictions: Sequence[
        Sequence[str]
    ],
    references: Sequence[
        Sequence[str]
    ],
) -> None:
    if not predictions:
        raise ProtocolMetricError(
            "predictions cannot be empty"
        )

    if len(predictions) != len(
        references
    ):
        raise ProtocolMetricError(
            "predictions and references "
            "must have the same length"
        )


def _validate_embeddings(
    generated: Tensor,
    target: Tensor,
) -> None:
    if (
        not isinstance(
            generated,
            Tensor,
        )
        or not isinstance(
            target,
            Tensor,
        )
    ):
        raise ProtocolMetricError(
            "embeddings must be torch tensors"
        )

    if (
        not generated.is_floating_point()
        or not target.is_floating_point()
    ):
        raise ProtocolMetricError(
            "embeddings must use floating dtype"
        )

    if (
        generated.ndim != 2
        or target.ndim != 2
    ):
        raise ProtocolMetricError(
            "embeddings must have shape "
            "[examples, dimensions]"
        )

    if (
        generated.shape
        != target.shape
    ):
        raise ProtocolMetricError(
            "generated and target embeddings "
            "must have the same shape"
        )

    if generated.shape[0] == 0:
        raise ProtocolMetricError(
            "embeddings cannot be empty"
        )

    if (
        generated.device
        != target.device
    ):
        raise ProtocolMetricError(
            "embeddings must use the same device"
        )

    if (
        not torch.all(
            torch.isfinite(
                generated
            )
        )
        or not torch.all(
            torch.isfinite(
                target
            )
        )
    ):
        raise ProtocolMetricError(
            "embeddings must be finite"
        )

    if torch.any(
        torch.linalg.vector_norm(
            generated,
            dim=-1,
        )
        == 0
    ):
        raise ProtocolMetricError(
            "generated embeddings "
            "cannot contain zero vectors"
        )

    if torch.any(
        torch.linalg.vector_norm(
            target,
            dim=-1,
        )
        == 0
    ):
        raise ProtocolMetricError(
            "target embeddings "
            "cannot contain zero vectors"
        )
