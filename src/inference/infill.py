from dataclasses import dataclass

import torch
from torch import nn

from src.diffusion.sampler import MaskReverseSampler
from src.encoding.candidates import clean_candidate_ids
from src.encoding.vocabulary import ModelVocabulary
from src.evaluation.structure_analysis import (
    analyze_structure,
)


class InfillError(ValueError):
    pass


@dataclass(frozen=True)
class InfilledExpression:
    tokens: tuple[str, ...]
    supported_valid: bool
    canonical_valid: bool


@dataclass(frozen=True)
class InfillResult:
    input_tokens: tuple[str, ...]
    mask_count: int
    samples: tuple[InfilledExpression, ...]


@torch.no_grad()
def infill_sequence(
    *,
    model: nn.Module,
    tokens: tuple[str, ...],
    vocabulary: ModelVocabulary,
    sampler: MaskReverseSampler,
    steps: int,
    samples: int = 1,
    seed: int = 42,
) -> InfillResult:
    if not tokens:
        raise InfillError("input sequence cannot be empty")

    max_len = getattr(model.config, "max_len", None)

    if (max_len is not None and len(tokens) > max_len):
        raise InfillError(
            f"input has {len(tokens)} tokens, "
            f"but model max_len is {max_len}"
        )

    if (isinstance(samples, bool) or not isinstance(samples, int) or samples <= 0):
        raise InfillError("samples must be a positive integer")

    if (isinstance(steps, bool) or not isinstance(steps, int) or steps <= 0):
        raise InfillError("steps must be a positive integer")

    if (isinstance(seed, bool) or not isinstance(seed, int) or seed < 0):
        raise InfillError("seed must be a non-negative integer")

    encoded = vocabulary.encode(tokens)

    candidate_ids_tuple = clean_candidate_ids(
        vocabulary
    )

    allowed_ids = set(candidate_ids_tuple) | {vocabulary.mask_id}

    for position, token_id in enumerate(encoded):
        if token_id not in allowed_ids:
            raise InfillError(
                f"token at position {position + 1} "
                "is not allowed in partial inference: "
                f"{tokens[position]!r}"
            )

    device = next(model.parameters()).device

    base_ids = torch.tensor(
        encoded,
        dtype=torch.long,
        device=device,
    )

    known_row = base_ids != vocabulary.mask_id # true = known, false = mask
    mask_count = int((~known_row).sum().item())

    if mask_count == 0:
        raise InfillError("input contains no MASK tokens")

    if mask_count == len(tokens):
        raise InfillError(
            "all positions are MASK; "
            "use the generate command instead"
        )

    attention_mask = torch.ones(
        (samples, len(tokens)),
        dtype=torch.bool,
        device=device,
    )

    known_tokens = base_ids.unsqueeze(0).expand(samples, -1)
    known_mask = known_row.unsqueeze(0).expand(samples, -1)

    generator = torch.Generator(device=device)
    generator.manual_seed(seed)

    reverse = sampler.sample(
        model=model,
        attention_mask=attention_mask,
        steps=steps,
        generator=generator,
        known_tokens=known_tokens,
        known_mask=known_mask,
    )

    generated = []

    for row in range(samples):
        decoded = tuple(
            vocabulary.decode(
                reverse.x0[row].tolist()
            )
        )

        analysis = analyze_structure(decoded)

        generated.append(
            InfilledExpression(
                tokens=decoded,
                supported_valid=analysis.supported_valid,
                canonical_valid=analysis.canonical_valid,
            )
        )

    return InfillResult(
        input_tokens=tokens,
        mask_count=mask_count,
        samples=tuple(generated),
    )
