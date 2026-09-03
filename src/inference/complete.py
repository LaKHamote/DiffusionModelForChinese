import math
from dataclasses import dataclass

import torch
from torch import nn

from src.encoding.candidates import clean_candidate_ids
from src.encoding.vocabulary import ModelVocabulary
from src.evaluation.structure_analysis import (
    analyze_structure,
)


class CompletionError(ValueError):
    pass


@dataclass(frozen=True)
class CandidatePrediction:
    token: str
    probability: float


@dataclass(frozen=True)
class MaskPrediction:
    position: int
    candidates: tuple[
        CandidatePrediction,
        ...
    ]


@dataclass(frozen=True)
class CompletionResult:
    input_tokens: tuple[str, ...]
    predicted_tokens: tuple[str, ...]
    time: float
    mask_count: int
    supported_valid: bool
    canonical_valid: bool
    predictions: tuple[
        MaskPrediction,
        ...
    ]


@torch.no_grad()
def complete_sequence(
    *,
    model: nn.Module,
    tokens: tuple[str, ...],
    vocabulary: ModelVocabulary,
    time: float | None = None,
    top_k: int = 5,
    strategy: str = "argmax",
    seed: int = 42,
) -> CompletionResult:
    if not tokens:
        raise CompletionError(
            "input sequence cannot be empty"
        )

    max_len = getattr(
        model.config,
        "max_len",
        None,
    )

    if (
        max_len is not None
        and len(tokens) > max_len
    ):
        raise CompletionError(
            f"input has {len(tokens)} tokens, "
            f"but model max_len is {max_len}"
        )

    if (
        isinstance(top_k, bool)
        or not isinstance(top_k, int)
        or top_k <= 0
    ):
        raise CompletionError(
            "top_k must be a positive integer"
        )

    if strategy not in (
        "argmax",
        "sample",
    ):
        raise CompletionError(
            "strategy must be 'argmax' or 'sample'"
        )

    if (
        isinstance(seed, bool)
        or not isinstance(seed, int)
        or seed < 0
    ):
        raise CompletionError(
            "seed must be a non-negative integer"
        )

    encoded = vocabulary.encode(
        tokens
    )

    candidate_ids_tuple = (
        clean_candidate_ids(
            vocabulary
        )
    )

    allowed_ids = (
        set(
            candidate_ids_tuple
        )
        | {
            vocabulary.mask_id
        }
    )

    for position, token_id in enumerate(
        encoded
    ):
        if token_id not in allowed_ids:
            raise CompletionError(
                f"token at position {position + 1} "
                "is not allowed in partial inference: "
                f"{tokens[position]!r}"
            )

    device = next(
        model.parameters()
    ).device

    x_t = torch.tensor(
        [
            encoded
        ],
        dtype=torch.long,
        device=device,
    )

    masked_positions = (
        x_t[0]
        == vocabulary.mask_id
    )

    mask_count = int(
        masked_positions
        .sum()
        .item()
    )

    if mask_count == 0:
        raise CompletionError(
            "input contains no MASK tokens"
        )

    if mask_count == len(
        tokens
    ):
        raise CompletionError(
            "all positions are MASK; "
            "use the generate command instead"
        )

    if time is None:
        resolved_time = (
            mask_count
            / len(tokens)
        )
    else:
        resolved_time = float(
            time
        )

    if (
        not math.isfinite(
            resolved_time
        )
        or not 0 < resolved_time < 1
    ):
        raise CompletionError(
            "time must satisfy 0 < t < 1"
        )

    t = torch.tensor(
        [
            resolved_time
        ],
        dtype=torch.float32,
        device=device,
    )

    was_training = model.training
    model.eval()

    try:
        log_scores = model(
            x_t,
            t,
        )
    finally:
        model.train(
            was_training
        )

    candidate_ids = torch.tensor(
        candidate_ids_tuple,
        dtype=torch.long,
        device=device,
    )

    masked_log_scores = (
        log_scores[
            0,
            masked_positions,
        ].index_select(
            dim=-1,
            index=candidate_ids,
        )
    )

    probabilities = torch.softmax(
        masked_log_scores,
        dim=-1,
    )

    prediction_count = min(
        top_k,
        len(
            candidate_ids_tuple
        ),
    )

    top_probabilities, top_indices = (
        probabilities.topk(
            prediction_count,
            dim=-1,
        )
    )

    if strategy == "argmax":
        chosen_indices = (
            probabilities.argmax(
                dim=-1
            )
        )
    else:
        generator = torch.Generator(
            device=device
        )

        generator.manual_seed(
            seed
        )

        chosen_indices = (
            torch.multinomial(
                probabilities,
                num_samples=1,
                replacement=True,
                generator=generator,
            )
            .squeeze(-1)
        )

    chosen_token_ids = (
        candidate_ids[
            chosen_indices
        ]
    )

    prediction_ids = (
        x_t[0].clone()
    )

    prediction_ids[
        masked_positions
    ] = chosen_token_ids

    predicted_tokens = tuple(
        vocabulary.decode(
            prediction_ids.tolist()
        )
    )

    analysis = analyze_structure(
        predicted_tokens
    )

    mask_indices = (
        masked_positions
        .nonzero(
            as_tuple=False
        )
        .flatten()
        .tolist()
    )

    predictions = []

    for row, position in enumerate(
        mask_indices
    ):
        candidates = []

        for probability, candidate_index in zip(
            top_probabilities[
                row
            ].tolist(),
            top_indices[
                row
            ].tolist(),
            strict=True,
        ):
            token_id = int(
                candidate_ids[
                    candidate_index
                ].item()
            )

            token = vocabulary.decode(
                (
                    token_id,
                )
            )[0]

            candidates.append(
                CandidatePrediction(
                    token=token,
                    probability=float(
                        probability
                    ),
                )
            )

        predictions.append(
            MaskPrediction(
                position=position,
                candidates=tuple(
                    candidates
                ),
            )
        )

    return CompletionResult(
        input_tokens=tokens,
        predicted_tokens=(
            predicted_tokens
        ),
        time=resolved_time,
        mask_count=mask_count,
        supported_valid=(
            analysis.supported_valid
        ),
        canonical_valid=(
            analysis.canonical_valid
        ),
        predictions=tuple(
            predictions
        ),
    )
