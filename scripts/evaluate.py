import argparse
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence
import random
import torch

from src.data.dataset import load_gold_dataset
from src.data.records import GoldExample
from src.diffusion.forward import MaskForwardProcess
from src.diffusion.sampler import MaskReverseSampler
from src.diffusion.schedule import LinearMaskSchedule
from src.encoding.candidates import clean_candidate_ids
from src.encoding.vocabulary import ModelVocabulary
from src.evaluation.generation import (
    KnownLengthGenerationConfig,
    evaluate_known_length_generation,
)
from src.evaluation.reconstruction import (
    ReconstructionConfig,
    evaluate_reconstruction,
)
from src.evaluation.inspection import (
    inspect_generation_examples,
    inspect_reconstruction_examples,
)
from src.models.absorbing_score import (
    AbsorbingScoreModel,
)
from src.models.transformer import (
    ScoreTransformer,
    count_trainable_parameters,
)
from src.training.batch import build_training_batch
from src.training.checkpoint import (
    checkpoint_vocabulary,
    load_checkpoint,
)
from src.training.config import (
    ExperimentConfig,
    load_experiment_config,
)
from src.training.trainer import (
    total_optimizer_steps,
)
from src.swwc.symbols import (
    CANONICAL_OPERATORS,
)


@dataclass
class ReconstructionAccumulator:
    active_tokens: int = 0
    masked_tokens: int = 0
    correct_masked_tokens: int = 0
    examples: int = 0
    exact_sequences: int = 0
    structural_matches: int = 0
    structurally_valid: int = 0


@dataclass(frozen=True)
class ReconstructionSummary:
    time: float
    masked_fraction: float
    masked_token_accuracy: float
    exact_sequence_accuracy: float
    structural_accuracy: float
    structural_validity: float


@dataclass(frozen=True)
class GenerationSummary:
    samples: int
    valid: int
    structural_validity: float
    canonical_valid: int
    canonical_structural_validity: float
    operator_counts: tuple[
        tuple[str, int],
        ...
    ]
    clipped_reveal_probabilities: int


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate an SWWC diffusion checkpoint."
        )
    )

    parser.add_argument(
        "checkpoint",
        type=Path,
    )

    parser.add_argument(
        "--config",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--split",
        choices=(
            "valid",
            "test",
            "both",
        ),
        default="both",
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--generation-steps",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--device",
        choices=(
            "auto",
            "cpu",
            "cuda",
        ),
        default=None,
    )

    parser.add_argument(
        "--show-examples",
        type=int,
        default=5,
    )

    parser.add_argument(
        "--example-time",
        type=float,
        default=0.5,
    )

    args = parser.parse_args()
    
    if args.show_examples < 0:
        raise ValueError(
            "--show-examples cannot be negative"
        )

    if not 0 < args.example_time < 1:
        raise ValueError(
            "--example-time must satisfy 0 < t < 1"
        )

    checkpoint_path = (
        args.checkpoint
    )

    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            checkpoint_path
        )

    config_path = (
        args.config
        if args.config is not None
        else checkpoint_path.parent
        / "config.toml"
    )

    if not config_path.is_file():
        raise FileNotFoundError(
            "could not find run config: "
            f"{config_path}"
        )

    config = load_experiment_config(
        config_path
    )

    batch_size = (
        args.batch_size
        if args.batch_size is not None
        else config.checkpoint.generation_batch_size
    )

    generation_steps = (
        args.generation_steps
        if args.generation_steps is not None
        else config.checkpoint.generation_steps
    )

    if batch_size <= 0:
        raise ValueError(
            "--batch-size must be positive"
        )

    if generation_steps <= 0:
        raise ValueError(
            "--generation-steps must be positive"
        )

    requested_device = (
        args.device
        if args.device is not None
        else config.run.device
    )

    device = _resolve_device(
        requested_device
    )

    vocabulary = checkpoint_vocabulary(
        checkpoint_path
    )

    candidate_ids = clean_candidate_ids(
        vocabulary
    )

    model_config = config.model.build(
        vocab_size=len(vocabulary),
        pad_id=vocabulary.pad_id,
    )

    backbone = ScoreTransformer(
        model_config
    )

    model = AbsorbingScoreModel(
        backbone=backbone,
        candidate_ids=candidate_ids,
    ).to(device)

    train_examples = load_gold_dataset(
        config.data.train_path
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.optimizer.learning_rate,
        weight_decay=(
            config.optimizer.weight_decay
        ),
    )

    optimizer_steps = total_optimizer_steps(
        example_count=len(
            train_examples
        ),
        config=config.trainer,
    )

    scheduler = (
        torch.optim.lr_scheduler
        .CosineAnnealingLR(
            optimizer,
            T_max=optimizer_steps,
        )
    )

    loaded = load_checkpoint(
        checkpoint_path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        vocabulary=vocabulary,
        restore_rng=False,
        map_location=device,
    )

    _validate_checkpoint(
        config=config,
        model_config=model_config,
        loaded=loaded,
    )

    model.eval()

    schedule = LinearMaskSchedule()

    forward_process = MaskForwardProcess(
        schedule=schedule,
        mask_id=vocabulary.mask_id,
        pad_id=vocabulary.pad_id,
    )

    sampler = MaskReverseSampler(
        schedule=schedule,
        vocab_size=len(vocabulary),
        candidate_ids=candidate_ids,
        mask_id=vocabulary.mask_id,
        pad_id=vocabulary.pad_id,
        sampling_epsilon=config.time_epsilon,
    )

    print(
        f"checkpoint={checkpoint_path}"
    )

    print(
        f"epoch={loaded.epoch} "
        f"best_epoch="
        f"{loaded.history.best_epoch} "
        f"best_valid_loss="
        f"{loaded.history.best_valid_loss:.4f}"
    )

    print(
        f"device={device} "
        f"vocab={len(vocabulary)} "
        f"morphemes="
        f"{len(vocabulary.morphemes)}"
    )

    print(
        f"parameters="
        f"{count_trainable_parameters(model):,}"
    )

    splits = []

    if args.split in (
        "valid",
        "both",
    ):
        splits.append(
            (
                "VALID",
                load_gold_dataset(
                    config.data.valid_path
                ),
            )
        )

    if args.split in (
        "test",
        "both",
    ):
        splits.append(
            (
                "TEST",
                load_gold_dataset(
                    config.data.test_path
                ),
            )
        )

    for split_name, examples in splits:
        _evaluate_split(
            name=split_name,
            examples=examples,
            model=model,
            vocabulary=vocabulary,
            forward_process=forward_process,
            sampler=sampler,
            config=config,
            batch_size=batch_size,
            generation_steps=(
                generation_steps
            ),
            show_examples=args.show_examples,
            example_time=args.example_time,
        )


def _evaluate_split(
    *,
    name: str,
    examples: Sequence[GoldExample],
    model,
    vocabulary: ModelVocabulary,
    forward_process: MaskForwardProcess,
    sampler: MaskReverseSampler,
    config: ExperimentConfig,
    batch_size: int,
    generation_steps: int,
    show_examples: int,
    example_time: float,
) -> None:
    print(
        f"\n{name} "
        f"examples={len(examples)}"
    )

    reconstruction = (
        _evaluate_reconstruction(
            examples=examples,
            model=model,
            vocabulary=vocabulary,
            forward_process=forward_process,
            times=config.evaluation.times,
            seed=config.evaluation.seed,
            batch_size=batch_size,
            max_len=config.trainer.max_len,
        )
    )

    print("\nRECONSTRUCTION")

    print(
        "time  masked   token    exact    struct   valid"
    )

    for level in reconstruction:
        print(
            f"{level.time:>4.1f}  "
            f"{level.masked_fraction:7.3f}  "
            f"{level.masked_token_accuracy:7.3f}  "
            f"{level.exact_sequence_accuracy:7.3f}  "
            f"{level.structural_accuracy:7.3f}  "
            f"{level.structural_validity:7.3f}"
        )

    generation = (
        _evaluate_generation(
            examples=examples,
            model=model,
            vocabulary=vocabulary,
            sampler=sampler,
            steps=generation_steps,
            seed=config.evaluation.seed,
            batch_size=batch_size,
            max_len=config.trainer.max_len,
        )
    )

    print(
        "\nKNOWN-LENGTH GENERATION"
    )

    supported_only = (
        generation.valid
        - generation.canonical_valid
    )

    print(
        f"steps={generation_steps} "
        f"samples={generation.samples} "
        f"supported_valid="
        f"{generation.valid} "
        f"SV-supported="
        f"{generation.structural_validity:.3f} "
        f"canonical_valid="
        f"{generation.canonical_valid} "
        f"SV-canonical="
        f"{generation.canonical_structural_validity:.3f} "
        f"supported_only="
        f"{supported_only} "
        f"clipped="
        f"{generation.clipped_reveal_probabilities}"
    )

    _print_operator_counts(
        generation
    )

    if show_examples > 0:
        selected = _select_examples(
            examples,
            count=show_examples,
            seed=config.evaluation.seed,
        )

        reconstruction_examples = (
            inspect_reconstruction_examples(
                model=model,
                examples=selected,
                vocabulary=vocabulary,
                forward_process=(
                    forward_process
                ),
                max_len=(
                    config.trainer.max_len
                ),
                time=example_time,
                seed=(
                    config.evaluation.seed
                    + 20_000
                ),
            )
        )

        print(
            f"\nRECONSTRUCTION EXAMPLES "
            f"t={example_time:.1f}"
        )

        for index, example in enumerate(
            reconstruction_examples,
            start=1,
        ):
            print(
                f"\n[{index}] "
                f"word={example.word} "
                f"exact={example.exact} "
                f"struct="
                f"{example.structural_match} "
                f"valid="
                f"{example.structurally_valid}"
            )

            print(
                "gold : "
                + _format_tokens(
                    example.gold_tokens
                )
            )

            print(
                "noisy: "
                + _format_tokens(
                    example.noisy_tokens
                )
            )

            print(
                "pred : "
                + _format_tokens(
                    example.predicted_tokens
                )
            )

        generation_examples = (
            inspect_generation_examples(
                model=model,
                examples=selected,
                vocabulary=vocabulary,
                sampler=sampler,
                max_len=(
                    config.trainer.max_len
                ),
                steps=generation_steps,
                seed=(
                    config.evaluation.seed
                    + 30_000
                ),
            )
        )

        print(
            "\nKNOWN-LENGTH GENERATION EXAMPLES"
        )

        for index, example in enumerate(
            generation_examples,
            start=1,
        ):
            print(
                f"\n[{index}] "
                f"length={example.length} "
                f"supported="
                f"{example.structurally_valid} "
                f"canonical="
                f"{example.canonical_valid}"
            )

            print(
                "pred : "
                + _format_tokens(
                    example.predicted_tokens
                )
            )


def _select_examples(
    examples: Sequence[GoldExample],
    *,
    count: int,
    seed: int,
) -> tuple[GoldExample, ...]:
    count = min(
        count,
        len(examples),
    )

    indices = random.Random(
        seed
    ).sample(
        range(len(examples)),
        count,
    )

    return tuple(
        examples[index]
        for index in indices
    )


def _format_tokens(
    tokens: tuple[str, ...],
) -> str:
    return " ".join(
        tokens
    )

def _print_operator_counts(
    generation: GenerationSummary,
) -> None:
    if not generation.operator_counts:
        print(
            "operators=none"
        )
        return

    total = sum(
        count
        for _, count
        in generation.operator_counts
    )

    noncanonical = tuple(
        (
            operator,
            count,
        )
        for operator, count
        in generation.operator_counts
        if operator
        not in CANONICAL_OPERATORS
    )

    print(
        "\nOPERATORS IN SUPPORTED-VALID GENERATIONS"
    )

    print(
        "operator       count    share"
    )

    for operator, count in (
        generation.operator_counts
    ):
        print(
            f"{operator:<13} "
            f"{count:>5}    "
            f"{count / total:>6.3f}"
        )

    noncanonical_count = sum(
        count
        for _, count
        in noncanonical
    )

    if noncanonical:
        detail = " ".join(
            f"{operator}={count}"
            for operator, count
            in noncanonical
        )
    else:
        detail = "none"

    print(
        f"operator_nodes={total} "
        f"noncanonical_nodes="
        f"{noncanonical_count} "
        f"noncanonical={detail}"
    )


def _evaluate_reconstruction(
    *,
    examples: Sequence[GoldExample],
    model,
    vocabulary: ModelVocabulary,
    forward_process: MaskForwardProcess,
    times: tuple[float, ...],
    seed: int,
    batch_size: int,
    max_len: int,
) -> tuple[
    ReconstructionSummary,
    ...
]:
    accumulators = {
        time: ReconstructionAccumulator()
        for time in times
    }

    device = _model_device(
        model
    )

    for batch_index, batch_examples in enumerate(
        _batches(
            examples,
            batch_size,
        )
    ):
        batch = build_training_batch(
            batch_examples,
            vocabulary=vocabulary,
            max_len=max_len,
            device=device,
        )

        result = evaluate_reconstruction(
            model=model,
            x0=batch.x0,
            attention_mask=batch.attention_mask,
            vocabulary=vocabulary,
            forward_process=forward_process,
            config=ReconstructionConfig(
                times=times,
                seed=(
                    seed
                    + batch_index
                    * len(times)
                ),
            ),
        )

        active_tokens = int(
            batch.attention_mask
            .sum()
            .item()
        )

        example_count = len(
            batch_examples
        )

        for level in result.levels:
            accumulator = (
                accumulators[
                    level.time
                ]
            )

            masked_tokens = int(
                round(
                    level.masked_fraction
                    * active_tokens
                )
            )

            masked_accuracy = (
                level.masked_token_accuracy
            )

            correct_masked_tokens = (
                0
                if masked_accuracy is None
                else int(
                    round(
                        masked_accuracy
                        * masked_tokens
                    )
                )
            )

            accumulator.active_tokens += (
                active_tokens
            )

            accumulator.masked_tokens += (
                masked_tokens
            )

            accumulator.correct_masked_tokens += (
                correct_masked_tokens
            )

            accumulator.examples += (
                example_count
            )

            accumulator.exact_sequences += int(
                round(
                    level.exact_sequence_accuracy
                    * example_count
                )
            )

            accumulator.structural_matches += int(
                round(
                    level.structural_accuracy
                    * example_count
                )
            )

            accumulator.structurally_valid += int(
                round(
                    level.structural_validity
                    * example_count
                )
            )

    summaries = []

    for time in times:
        accumulator = (
            accumulators[time]
        )

        if accumulator.masked_tokens == 0:
            masked_token_accuracy = (
                math.nan
            )
        else:
            masked_token_accuracy = (
                accumulator.correct_masked_tokens
                / accumulator.masked_tokens
            )

        summaries.append(
            ReconstructionSummary(
                time=time,
                masked_fraction=(
                    accumulator.masked_tokens
                    / accumulator.active_tokens
                ),
                masked_token_accuracy=(
                    masked_token_accuracy
                ),
                exact_sequence_accuracy=(
                    accumulator.exact_sequences
                    / accumulator.examples
                ),
                structural_accuracy=(
                    accumulator.structural_matches
                    / accumulator.examples
                ),
                structural_validity=(
                    accumulator.structurally_valid
                    / accumulator.examples
                ),
            )
        )

    return tuple(
        summaries
    )


def _evaluate_generation(
    *,
    examples: Sequence[GoldExample],
    model,
    vocabulary: ModelVocabulary,
    sampler: MaskReverseSampler,
    steps: int,
    seed: int,
    batch_size: int,
    max_len: int,
) -> GenerationSummary:
    device = _model_device(
        model
    )

    samples = 0
    valid = 0
    canonical_valid = 0
    clipped = 0

    operator_counts: Counter[str] = (
        Counter()
    )

    for batch_index, batch_examples in enumerate(
        _batches(
            examples,
            batch_size,
        )
    ):
        batch = build_training_batch(
            batch_examples,
            vocabulary=vocabulary,
            max_len=max_len,
            device=device,
        )

        result = (
            evaluate_known_length_generation(
                model=model,
                attention_mask=(
                    batch.attention_mask
                ),
                vocabulary=vocabulary,
                sampler=sampler,
                config=(
                    KnownLengthGenerationConfig(
                        steps=steps,
                        seed=(
                            seed
                            + 10_000
                            + batch_index
                        ),
                    )
                ),
            )
        )

        samples += (
            result.sample_count
        )

        valid += (
            result.valid_count
        )

        canonical_valid += (
            result.canonical_valid_count
        )

        operator_counts.update(
            dict(
                result.operator_counts
            )
        )

        clipped += (
            result
            .clipped_reveal_probabilities
        )

    return GenerationSummary(
        samples=samples,
        valid=valid,
        structural_validity=(
            valid
            / samples
        ),
        canonical_valid=(
            canonical_valid
        ),
        canonical_structural_validity=(
            canonical_valid
            / samples
        ),
        operator_counts=tuple(
            sorted(
                operator_counts.items(),
                key=lambda item: (
                    -item[1],
                    item[0],
                ),
            )
        ),
        clipped_reveal_probabilities=(
            clipped
        ),
    )


def _validate_checkpoint(
    *,
    config: ExperimentConfig,
    model_config,
    loaded,
) -> None:
    if loaded.model_config != model_config:
        raise RuntimeError(
            "checkpoint model configuration mismatch"
        )

    if (
        loaded.trainer_config
        != config.trainer
    ):
        raise RuntimeError(
            "checkpoint trainer configuration mismatch"
        )

    if (
        loaded.evaluation_config
        != config.evaluation
    ):
        raise RuntimeError(
            "checkpoint evaluation configuration mismatch"
        )

    if not math.isclose(
        loaded.time_epsilon,
        config.time_epsilon,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise RuntimeError(
            "checkpoint diffusion epsilon mismatch"
        )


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
    model,
) -> torch.device:
    return next(
        model.parameters()
    ).device


def _resolve_device(
    requested: str,
) -> torch.device:
    if requested == "auto":
        return torch.device(
            "cuda"
            if torch.cuda.is_available()
            else "cpu"
        )

    if (
        requested == "cuda"
        and not torch.cuda.is_available()
    ):
        raise RuntimeError(
            "CUDA was requested but is unavailable"
        )

    return torch.device(
        requested
    )


if __name__ == "__main__":
    main()
