from collections import Counter
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from src.diffusion.sampler import MaskReverseSampler
from src.encoding.vocabulary import ModelVocabulary
from src.evaluation.structure_analysis import (
    analyze_structure,
)


class GenerationError(ValueError):
    pass


@dataclass(frozen=True)
class KnownLengthGenerationConfig:
    steps: int = 50
    seed: int = 42

    def __post_init__(self) -> None:
        if (
            isinstance(self.steps, bool)
            or not isinstance(self.steps, int)
            or self.steps <= 0
        ):
            raise GenerationError(
                "steps must be a positive integer"
            )

        if (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
            or self.seed < 0
        ):
            raise GenerationError(
                "seed must be a non-negative integer"
            )


@dataclass(frozen=True)
class KnownLengthGenerationResult:
    sample_count: int
    valid_count: int
    structural_validity: float
    canonical_valid_count: int
    canonical_structural_validity: float
    operator_counts: tuple[
        tuple[str, int],
        ...
    ]
    clipped_reveal_probabilities: int


@torch.no_grad()
def evaluate_known_length_generation(
    *,
    model: nn.Module,
    attention_mask: Tensor,
    vocabulary: ModelVocabulary,
    sampler: MaskReverseSampler,
    config: KnownLengthGenerationConfig = (
        KnownLengthGenerationConfig()
    ),
) -> KnownLengthGenerationResult:
    _validate_attention_mask(
        attention_mask
    )

    generator = torch.Generator(
        device=attention_mask.device
    )

    generator.manual_seed(
        config.seed
    )

    sample = sampler.sample(
        model=model,
        attention_mask=attention_mask,
        steps=config.steps,
        generator=generator,
    )

    valid_count = 0
    canonical_valid_count = 0

    operator_counts: Counter[str] = (
        Counter()
    )

    for row in range(
        sample.x0.shape[0]
    ):
        active = attention_mask[
            row
        ]

        tokens = tuple(
            vocabulary.decode(
                sample.x0[
                    row
                ][active].tolist()
            )
        )

        analysis = analyze_structure(
            tokens
        )

        if not analysis.supported_valid:
            continue

        valid_count += 1

        operator_counts.update(
            analysis.operators
        )

        if analysis.canonical_valid:
            canonical_valid_count += 1

    sample_count = (
        sample.x0.shape[0]
    )

    sorted_operator_counts = tuple(
        sorted(
            operator_counts.items(),
            key=lambda item: (
                -item[1],
                item[0],
            ),
        )
    )

    return KnownLengthGenerationResult(
        sample_count=sample_count,
        valid_count=valid_count,
        structural_validity=(
            valid_count
            / sample_count
        ),
        canonical_valid_count=(
            canonical_valid_count
        ),
        canonical_structural_validity=(
            canonical_valid_count
            / sample_count
        ),
        operator_counts=(
            sorted_operator_counts
        ),
        clipped_reveal_probabilities=(
            sample
            .clipped_reveal_probabilities
        ),
    )


def _validate_attention_mask(
    attention_mask: Tensor,
) -> None:
    if not isinstance(
        attention_mask,
        Tensor,
    ):
        raise GenerationError(
            "attention_mask must be a torch.Tensor"
        )

    if attention_mask.dtype != torch.bool:
        raise GenerationError(
            "attention_mask must be boolean"
        )

    if attention_mask.ndim != 2:
        raise GenerationError(
            "attention_mask must have shape "
            "[batch, sequence]"
        )

    if (
        attention_mask.shape[0] == 0
        or attention_mask.shape[1] == 0
    ):
        raise GenerationError(
            "attention_mask cannot have empty dimensions"
        )

    if not torch.all(
        attention_mask.any(
            dim=1
        )
    ):
        raise GenerationError(
            "every example must contain "
            "at least one active position"
        )
