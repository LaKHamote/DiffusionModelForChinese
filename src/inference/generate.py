from dataclasses import dataclass

import torch
from torch import nn

from src.diffusion.sampler import (
    MaskReverseSampler,
)
from src.encoding.vocabulary import ModelVocabulary
from src.evaluation.structure_analysis import (
    analyze_structure,
)


class GenerationInferenceError(ValueError):
    pass


@dataclass(frozen=True)
class GeneratedExpression:
    tokens: tuple[str, ...]
    supported_valid: bool
    canonical_valid: bool


@dataclass(frozen=True)
class GenerationTraceStep:
    step: int
    time: float
    tokens: tuple[str, ...]
    remaining_masks: int


@dataclass(frozen=True)
class GenerationInferenceResult:
    samples: tuple[
        GeneratedExpression,
        ...
    ]
    trace: tuple[
        GenerationTraceStep,
        ...
    ]
    clipped_reveal_probabilities: int


@torch.no_grad()
def generate_known_length(
    *,
    model: nn.Module,
    vocabulary: ModelVocabulary,
    sampler: MaskReverseSampler,
    length: int,
    samples: int,
    steps: int,
    seed: int,
    return_trace: bool = False,
) -> GenerationInferenceResult:
    if (
        isinstance(length, bool)
        or not isinstance(length, int)
        or length < 2
    ):
        raise GenerationInferenceError(
            "length must be an integer >= 2"
        )

    max_len = getattr(
        model.config,
        "max_len",
        None,
    )

    if (
        max_len is not None
        and length > max_len
    ):
        raise GenerationInferenceError(
            f"length {length} exceeds "
            f"model max_len {max_len}"
        )

    if (
        isinstance(samples, bool)
        or not isinstance(samples, int)
        or samples <= 0
    ):
        raise GenerationInferenceError(
            "samples must be a positive integer"
        )

    if (
        isinstance(steps, bool)
        or not isinstance(steps, int)
        or steps <= 0
    ):
        raise GenerationInferenceError(
            "steps must be a positive integer"
        )

    if (
        isinstance(seed, bool)
        or not isinstance(seed, int)
        or seed < 0
    ):
        raise GenerationInferenceError(
            "seed must be a non-negative integer"
        )

    device = next(
        model.parameters()
    ).device

    attention_mask = torch.ones(
        (
            samples,
            length,
        ),
        dtype=torch.bool,
        device=device,
    )

    generator = torch.Generator(
        device=device
    )

    generator.manual_seed(
        seed
    )

    reverse = sampler.sample(
        model=model,
        attention_mask=attention_mask,
        steps=steps,
        generator=generator,
        return_trace=return_trace,
    )

    generated = []

    for row in range(
        samples
    ):
        tokens = tuple(
            vocabulary.decode(
                reverse.x0[
                    row
                ].tolist()
            )
        )

        analysis = analyze_structure(
            tokens
        )

        generated.append(
            GeneratedExpression(
                tokens=tokens,
                supported_valid=(
                    analysis.supported_valid
                ),
                canonical_valid=(
                    analysis.canonical_valid
                ),
            )
        )

    trace = []

    if return_trace:
        for item in reverse.trace:
            tokens = tuple(
                vocabulary.decode(
                    item.x_t[
                        0
                    ].tolist()
                )
            )

            trace.append(
                GenerationTraceStep(
                    step=item.step,
                    time=item.time,
                    tokens=tokens,
                    remaining_masks=(
                        item.remaining_masks
                    ),
                )
            )

    return GenerationInferenceResult(
        samples=tuple(
            generated
        ),
        trace=tuple(
            trace
        ),
        clipped_reveal_probabilities=(
            reverse
            .clipped_reveal_probabilities
        ),
    )
