from dataclasses import dataclass

import torch
from torch import Tensor, nn

from src.data.records import GoldExample
from src.diffusion.forward import MaskForwardProcess
from src.diffusion.sampler import MaskReverseSampler
from src.encoding.candidates import clean_candidate_ids
from src.encoding.depths import (
    noisy_depth_ids,
)
from src.encoding.vocabulary import ModelVocabulary
from src.evaluation.metrics import (
    structural_match,
    structurally_valid,
)
from src.training.batch import build_training_batch
from src.evaluation.structure_analysis import (
    analyze_structure,
)

@dataclass(frozen=True)
class ReconstructionExample:
    word: str
    gold_tokens: tuple[str, ...]
    noisy_tokens: tuple[str, ...]
    predicted_tokens: tuple[str, ...]
    exact: bool
    structural_match: bool
    structurally_valid: bool


@dataclass(frozen=True)
class GenerationExample:
    length: int
    predicted_tokens: tuple[str, ...]
    structurally_valid: bool
    canonical_valid: bool

@torch.no_grad()
def inspect_reconstruction_examples(
    *,
    model: nn.Module,
    examples: tuple[GoldExample, ...],
    vocabulary: ModelVocabulary,
    forward_process: MaskForwardProcess,
    max_len: int,
    time: float,
    seed: int,
) -> tuple[ReconstructionExample, ...]:
    if not examples:
        return ()

    device = next(
        model.parameters()
    ).device

    batch = build_training_batch(
        examples,
        vocabulary=vocabulary,
        max_len=max_len,
        device=device,
    )

    t = torch.full(
        (len(examples),),
        time,
        dtype=torch.float32,
        device=device,
    )

    generator = torch.Generator(
        device=device
    )
    generator.manual_seed(
        seed
    )

    noisy = forward_process.sample(
        batch.x0,
        t,
        generator=generator,
    )

    was_training = model.training
    model.eval()

    depth_ids = noisy_depth_ids(
        batch.depths,
        noisy.masked_positions,
    )

    try:
        log_scores = model(
            noisy.x_t,
            t,
            depth_ids,
        )
    finally:
        model.train(
            was_training
        )

    candidate_ids = torch.tensor(
        clean_candidate_ids(
            vocabulary
        ),
        dtype=torch.long,
        device=device,
    )

    candidate_log_scores = (
        log_scores.index_select(
            dim=-1,
            index=candidate_ids,
        )
    )

    selected_candidates = (
        candidate_log_scores.argmax(
            dim=-1
        )
    )

    predicted_ids = candidate_ids[
        selected_candidates
    ]

    prediction = torch.where(
        noisy.masked_positions,
        predicted_ids,
        noisy.x_t,
    )

    results = []

    for row, example in enumerate(
        examples
    ):
        active = batch.attention_mask[
            row
        ]

        gold_tokens = tuple(
            vocabulary.decode(
                batch.x0[
                    row
                ][active].tolist()
            )
        )

        noisy_tokens = tuple(
            vocabulary.decode(
                noisy.x_t[
                    row
                ][active].tolist()
            )
        )

        predicted_tokens = tuple(
            vocabulary.decode(
                prediction[
                    row
                ][active].tolist()
            )
        )

        results.append(
            ReconstructionExample(
                word=example.word,
                gold_tokens=gold_tokens,
                noisy_tokens=noisy_tokens,
                predicted_tokens=predicted_tokens,
                exact=(
                    gold_tokens
                    == predicted_tokens
                ),
                structural_match=(
                    structural_match(
                        gold_tokens,
                        predicted_tokens,
                    )
                ),
                structurally_valid=(
                    structurally_valid(
                        predicted_tokens
                    )
                ),
            )
        )

    return tuple(
        results
    )


@torch.no_grad()
def inspect_generation_examples(
    *,
    model: nn.Module,
    examples: tuple[GoldExample, ...],
    vocabulary: ModelVocabulary,
    sampler: MaskReverseSampler,
    max_len: int,
    steps: int,
    seed: int,
) -> tuple[GenerationExample, ...]:
    if not examples:
        return ()

    device = next(
        model.parameters()
    ).device

    batch = build_training_batch(
        examples,
        vocabulary=vocabulary,
        max_len=max_len,
        device=device,
    )

    generator = torch.Generator(
        device=device
    )
    generator.manual_seed(
        seed
    )

    sample = sampler.sample(
        model=model,
        attention_mask=(
            batch.attention_mask
        ),
        steps=steps,
        generator=generator,
    )

    results = []

    for row in range(
        len(examples)
    ):
        active = batch.attention_mask[
            row
        ]

        predicted_tokens = tuple(
            vocabulary.decode(
                sample.x0[
                    row
                ][active].tolist()
            )
        )

        analysis = analyze_structure(
            predicted_tokens
        )

        results.append(
            GenerationExample(
                length=int(
                    active.sum().item()
                ),
                predicted_tokens=(
                    predicted_tokens
                ),
                structurally_valid=(
                    analysis.supported_valid
                ),
                canonical_valid=(
                    analysis.canonical_valid
                ),
            )
        )

    return tuple(
        results
    )
