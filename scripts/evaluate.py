import argparse
import random
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from src.data.dataset import load_gold_dataset
from src.data.records import GoldExample
from src.domain import DomainKind
from src.diffusion.forward import MaskForwardProcess
from src.diffusion.sampler import MaskReverseSampler
from src.diffusion.schedule import LinearMaskSchedule
from src.encoding.candidates import clean_candidate_ids
from src.encoding.depths import noisy_depth_ids
from src.encoding.vocabulary import ModelVocabulary
from src.evaluation.error_analysis import (
    ReconstructionErrorBreakdown,
    reconstruction_error_breakdown,
)
from src.evaluation.generalization import (
    TrainingStructureProfile,
    build_training_structure_profile,
    classify_structural_novelty,
    observe_structure,
)
from src.evaluation.generation import (
    HierarchicalCompositionCounts,
    KnownLengthGenerationConfig,
    classify_combined_operators,
    operator_depth,
    evaluate_known_length_generation,
)
from src.evaluation.inspection import (
    GenerationExample,
    inspect_generation_examples,
)
from src.evaluation.metrics import (
    sequence_exact_match,
    structural_match,
)
from src.evaluation.protocol_metrics import (
    ProtocolRate,
    structural_accuracy,
    structural_generalization,
)
from src.evaluation.structure_analysis import (
    analyze_structure,
)
from src.models.absorbing_score import (
    AbsorbingScoreModel,
)
from src.models.transformer import (
    ScoreTransformer,
    count_trainable_parameters,
)
from src.swpc_swwc.parser import parse as parse_combined
from src.swwc.symbols import (
    CANONICAL_OPERATORS,
    SUPPORTED_OPERATORS as SWWC_OPERATORS,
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


@dataclass(frozen=True)
class ReconstructionExample:
    word: str
    gold: tuple[str, ...]
    noisy: tuple[str, ...]
    prediction: tuple[str, ...]
    exact: bool
    structural_match: bool
    supported_valid: bool
    canonical_valid: bool


@dataclass(frozen=True)
class MseqDiagnostics:
    gold: int
    masked: int
    recovered: int
    false_positive: int
    words_with_mseq: int
    words_exact: int


@dataclass(frozen=True)
class PairedLevelResult:
    time: float
    sa: ProtocolRate
    sg: ProtocolRate | None
    sg_candidates: int
    masked_fraction: float
    masked_token_accuracy: float | None
    structural_match_rate: float
    supported_valid_rate: float
    canonical_valid_rate: float
    error_breakdown: ReconstructionErrorBreakdown
    error_examples: tuple[ReconstructionExample, ...]
    mseq_diagnostics: MseqDiagnostics | None = None


@dataclass(frozen=True)
class GenerationResult:
    svr: ProtocolRate
    supported_valid: ProtocolRate
    supported_only: int
    operator_counts: tuple[tuple[str, int], ...]
    clipped_reveal_probabilities: int
    hierarchical: HierarchicalCompositionCounts | None = None
    operator_depth_counts: tuple[tuple[int, int], ...] = ()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate structural discrete diffusion "
            "with protocol metrics and diagnostics."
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
        "--domain",
        choices=tuple(
            domain.value
            for domain in DomainKind
        ),
        default=None,
        help=(
            "Assert the domain stored by the "
            "checkpoint."
        ),
    )

    parser.add_argument(
        "--split",
        choices=(
            "valid",
            "test",
            "both",
        ),
        default="valid",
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
        "--examples",
        dest="example_count",
        type=int,
        default=0,
        help=("Show this many reconstruction error and known-length generation examples."),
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

    args = parser.parse_args()

    if not args.checkpoint.is_file():
        raise FileNotFoundError(args.checkpoint)

    if args.example_count < 0:
        raise ValueError("--examples cannot be negative")

    config_path = (
        args.config if args.config is not None else (args.checkpoint.parent / "config.toml")
    )

    if not config_path.is_file():
        raise FileNotFoundError(f"could not find run config: {config_path}")

    config = load_experiment_config(
        config_path,
        allow_legacy_swwc=True,
    )

    vocabulary = checkpoint_vocabulary(
        args.checkpoint
    )

    if config.domain is not vocabulary.domain:
        raise RuntimeError(
            "config domain does not match "
            "checkpoint domain: "
            f"config={config.domain.value!r}, "
            f"checkpoint={vocabulary.domain.value!r}"
        )

    if args.domain is not None:
        requested_domain = DomainKind(
            args.domain
        )

        if requested_domain is not vocabulary.domain:
            parser.error(
                "--domain "
                f"{requested_domain.value!r} "
                "does not match checkpoint domain "
                f"{vocabulary.domain.value!r}"
            )

    device = _resolve_device(
        args.device
        if args.device is not None
        else config.run.device
    )

    batch_size = (
        args.batch_size
        if args.batch_size is not None
        else (config.checkpoint.generation_batch_size)
    )

    generation_steps = (
        args.generation_steps
        if args.generation_steps is not None
        else (config.checkpoint.generation_steps)
    )

    if batch_size <= 0:
        raise ValueError("--batch-size must be positive")

    if generation_steps <= 0:
        raise ValueError("--generation-steps must be positive")

    candidate_ids = clean_candidate_ids(
        vocabulary
    )

    schedule = LinearMaskSchedule(epsilon=config.time_epsilon)

    model_config = config.model.build(
        vocab_size=len(vocabulary),
        pad_id=vocabulary.pad_id,
    )

    model = AbsorbingScoreModel(
        backbone=ScoreTransformer(model_config),
        candidate_ids=candidate_ids,
        schedule=schedule,
    ).to(device)

    train_examples = load_gold_dataset(
        config.data.train_path,
        domain=config.domain,
    )

    training_profile = _build_training_profile(
        train_examples,
        domain=config.domain,
    )

    loaded = load_checkpoint(
        args.checkpoint,
        model=model,
        vocabulary=vocabulary,
        restore_training_state=False,
        restore_rng=False,
        map_location=device,
    )

    if loaded.model_config != model_config:
        raise RuntimeError(
            "checkpoint model configuration mismatch"
        )

    if loaded.trainer_config != config.trainer:
        raise RuntimeError(
            "checkpoint trainer configuration mismatch"
        )

    if loaded.evaluation_config != config.evaluation:
        raise RuntimeError(
            "checkpoint evaluation configuration mismatch"
        )

    if loaded.time_epsilon != config.time_epsilon:
        raise RuntimeError(
            "checkpoint diffusion epsilon mismatch"
        )

    model.eval()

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
        sampling_epsilon=(config.time_epsilon),
    )

    print(
        "STRUCTURAL DIFFUSION EVALUATION "
        f"— {config.domain.value.upper()}"
    )

    print(f"checkpoint={args.checkpoint}")

    print(
        f"epoch={loaded.epoch} "
        f"best_loss_epoch="
        f"{loaded.history.best_epoch} "
        f"best_valid_loss="
        f"{loaded.history.best_valid_loss:.4f}"
    )

    print(
        f"device={device} "
        f"vocab={len(vocabulary)} "
        f"content_tokens="
        f"{len(vocabulary.content_tokens)}"
    )

    print(f"parameters={count_trainable_parameters(model):,}")

    print(f"train_examples={len(train_examples)} train_max_depth={training_profile.max_depth}")

    splits = []

    if args.split in (
        "valid",
        "both",
    ):
        splits.append(
            (
                "VALID",
                load_gold_dataset(
                    config.data.valid_path,
                    domain=config.domain,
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
                    config.data.test_path,
                    domain=config.domain,
                ),
            )
        )

    for name, examples in splits:
        _evaluate_split(
            name=name,
            examples=examples,
            training_profile=(training_profile),
            model=model,
            vocabulary=vocabulary,
            forward_process=(forward_process),
            sampler=sampler,
            config=config,
            batch_size=batch_size,
            generation_steps=(generation_steps),
            example_count=(args.example_count),
            device=device,
        )


def _build_training_profile(
    examples: Sequence[GoldExample],
    *,
    domain: DomainKind,
) -> TrainingStructureProfile:
    return build_training_structure_profile(
        tuple(
            observe_structure(
                tokens=(example.sequence.tokens),
                depths=(example.sequence.depths),
                domain=domain,
            )
            for example in examples
        )
    )


def _evaluate_split(
    *,
    name: str,
    examples: Sequence[GoldExample],
    training_profile: TrainingStructureProfile,
    model: nn.Module,
    vocabulary: ModelVocabulary,
    forward_process: MaskForwardProcess,
    sampler: MaskReverseSampler,
    config: ExperimentConfig,
    batch_size: int,
    generation_steps: int,
    example_count: int,
    device: torch.device,
) -> None:
    print(f"\n{name} examples={len(examples)}")

    novelty = _novel_flags(
        examples,
        training_profile,
        domain=config.domain,
    )

    sg_candidates = sum(novelty)

    paired_results = []

    for index, time in enumerate(config.evaluation.times):
        result = _evaluate_paired_level(
            examples=examples,
            is_novel=novelty,
            model=model,
            vocabulary=vocabulary,
            forward_process=(forward_process),
            time=float(time),
            seed=(config.evaluation.seed + index),
            batch_size=batch_size,
            max_len=(config.trainer.max_len),
            example_count=(example_count),
            device=device,
        )

        paired_results.append(result)

    generation = _evaluate_generation(
        examples=examples,
        model=model,
        vocabulary=vocabulary,
        sampler=sampler,
        steps=generation_steps,
        seed=config.evaluation.seed,
        batch_size=batch_size,
        max_len=config.trainer.max_len,
        device=device,
    )

    if config.domain is DomainKind.SWWC:
        print("\nOFFICIAL STAGE 9 — SWWC")

    elif config.domain is DomainKind.SWPC:
        print("\nSWWC-ALIGNED STRUCTURAL METRICS — SWPC")

    elif config.domain is DomainKind.SWPC_SWWC:
        print("\nCOMBINED STRUCTURAL METRICS — SWPC-SWWC")

    print("\nSA — Structural Accuracy")

    print("definition=exact token-sequence match against paired gold")

    print("operationalization=paired reconstruction at configured corruption levels")

    print(
        "protocol_target=>0.80 "
        "official_single_value=N/A "
        "reason=protocol does not specify "
        "a unique reconstruction level"
    )

    for result in paired_results:
        print(f"SA@{result.time:.1f}={result.sa.rate:.3f} ({result.sa.correct}/{result.sa.total})")

    print("\nSG — Structural Generalization")

    print("definition=exact match restricted to unseen depth or structural composition")

    print("operationalization=paired reconstruction on eligible generalization examples")

    print(
        "protocol_target=>0.60 "
        "official_single_value=N/A "
        "reason=protocol does not specify "
        "a unique reconstruction level"
    )

    print(f"candidates={sg_candidates}")

    if sg_candidates == 1:
        print("inference_note=only one eligible example; estimate is not stable")

    for result in paired_results:
        if result.sg is None:
            print(f"SG@{result.time:.1f}=N/A reason=no eligible examples")
        else:
            print(
                f"SG@{result.time:.1f}={result.sg.rate:.3f} ({result.sg.correct}/{result.sg.total})"
            )

    print("\nSVR — Structural Validity Rate")

    print(
        f"SVR="
        f"{generation.svr.rate:.3f} "
        f"({generation.svr.correct}/"
        f"{generation.svr.total}) "
        f"target=>0.95 "
        f"{_status(generation.svr.rate, 0.95)}"
    )

    if config.domain is DomainKind.SWWC:
        print(
            "operationalization="
            "canonical SWWC validity after "
            "all-MASK reverse diffusion with "
            "known target length"
        )

    elif config.domain is DomainKind.SWPC:
        print(
            "operationalization="
            "SWPC grammar validity after "
            "all-MASK reverse diffusion with "
            "known target length"
        )
        print(
            "canonical_note="
            "SWPC v1 has no narrower canonical "
            "subset; compatibility canonical "
            "values equal supported validity"
        )

    elif config.domain is DomainKind.SWPC_SWWC:
        print(
            "operationalization="
            "canonical combined SWPC-SWWC validity "
            "after all-MASK reverse diffusion "
            "with known target length"
        )
        print(
            "canonical_note="
            "SWPC operators and MSEQ are neutral; "
            "only noncanonical SWWC operators "
            "affect canonical validity"
        )

    print("\nTDR — Trap Detection Rate")

    print("TDR=N/A reason=official Stage-7 trap annotations are unavailable")

    print("\nSemantic Similarity")

    print(
        "SemanticSimilarity=N/A "
        "reason=out of scope for this "
        "implementation; handled by "
        "separate LLM evaluation workstream"
    )

    print("\nDIAGNOSTICS")

    if config.domain is DomainKind.SWPC_SWWC:
        _print_hierarchical_composition(
            examples=examples,
            generation=generation,
        )

        _print_operator_depth_comparison(
            examples=examples,
            generation=generation,
        )

    _print_reconstruction_diagnostics(paired_results)

    if config.domain is DomainKind.SWPC_SWWC:
        _print_mseq_diagnostics(paired_results)

    _print_generation_diagnostics(
        generation=generation,
        steps=generation_steps,
        domain=config.domain,
    )

    if example_count > 0:
        _print_reconstruction_examples(paired_results)

        selected_examples = _select_examples(
            examples,
            count=example_count,
            seed=config.evaluation.seed,
        )

        generation_examples = inspect_generation_examples(
            model=model,
            examples=selected_examples,
            vocabulary=vocabulary,
            sampler=sampler,
            max_len=(config.trainer.max_len),
            steps=generation_steps,
            seed=(config.evaluation.seed + 30_000),
        )

        _print_generation_examples(generation_examples)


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

    indices = random.Random(seed).sample(
        range(len(examples)),
        count,
    )

    return tuple(examples[index] for index in indices)


def _print_generation_examples(
    examples: Sequence[GenerationExample],
) -> None:
    print("\nKNOWN-LENGTH GENERATION EXAMPLES")

    if not examples:
        print("none")
        return

    for index, example in enumerate(
        examples,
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

        print("pred : " + " ".join(example.predicted_tokens))


def _print_reconstruction_diagnostics(
    results: Sequence[PairedLevelResult],
) -> None:
    print("\nRECONSTRUCTION")

    print("time  masked   token   exact   struct   supported   canonical")

    for result in results:
        token = (
            float("nan")
            if (result.masked_token_accuracy is None)
            else (result.masked_token_accuracy)
        )

        print(
            f"{result.time:>4.1f}  "
            f"{result.masked_fraction:>7.3f}  "
            f"{token:>6.3f}  "
            f"{result.sa.rate:>6.3f}  "
            f"{result.structural_match_rate:>7.3f}  "
            f"{result.supported_valid_rate:>9.3f}  "
            f"{result.canonical_valid_rate:>9.3f}"
        )

    print("\nRECONSTRUCTION ERROR BREAKDOWN")

    for result in results:
        breakdown = result.error_breakdown

        total = result.sa.total

        structural_failures = total - round(result.structural_match_rate * total)

        supported_invalid = total - round(result.supported_valid_rate * total)

        canonical_invalid = total - round(result.canonical_valid_rate * total)

        print(
            f"\nt={result.time:.1f} "
            f"non_exact="
            f"{breakdown.non_exact_sequences} "
            f"token_errors="
            f"{breakdown.total_token_errors} "
            f"structural_mismatch="
            f"{structural_failures} "
            f"supported_invalid="
            f"{supported_invalid} "
            f"canonical_invalid="
            f"{canonical_invalid}"
        )

        print("category      token_errors  share   affected_examples")

        for item in breakdown.categories:
            share = (
                item.token_errors / breakdown.total_token_errors
                if breakdown.total_token_errors
                else 0.0
            )

            affected_share = (
                item.affected_sequences / breakdown.non_exact_sequences
                if breakdown.non_exact_sequences
                else 0.0
            )

            print(
                f"{item.category:<12} "
                f"{item.token_errors:>12} "
                f"{share:>6.3f}   "
                f"{item.affected_sequences:>4}/"
                f"{breakdown.non_exact_sequences:<4} "
                f"({affected_share:.3f})"
            )


def _print_generation_diagnostics(
    *,
    generation: GenerationResult,
    steps: int,
    domain: DomainKind,
) -> None:
    parse_invalid = generation.svr.total - generation.supported_valid.correct

    canonical_failures = generation.svr.total - generation.svr.correct

    print("\nKNOWN-LENGTH GENERATION")

    print(
        f"steps={steps} "
        f"samples={generation.svr.total} "
        f"supported_valid="
        f"{generation.supported_valid.correct} "
        f"SV-supported="
        f"{generation.supported_valid.rate:.3f} "
        f"canonical_valid="
        f"{generation.svr.correct} "
        f"SV-canonical="
        f"{generation.svr.rate:.3f} "
        f"supported_only="
        f"{generation.supported_only} "
        f"clipped="
        f"{generation.clipped_reveal_probabilities}"
    )

    print(
        f"canonical_failures="
        f"{canonical_failures} "
        f"parse_invalid="
        f"{parse_invalid} "
        f"supported_noncanonical="
        f"{generation.supported_only}"
    )

    operator_nodes = sum(count for _, count in generation.operator_counts)

    if operator_nodes == 0:
        print("\nOPERATORS IN SUPPORTED-VALID GENERATIONS")

        print("none")

        return

    print("\nOPERATORS IN SUPPORTED-VALID GENERATIONS")

    print("operator       count    share")

    for operator, count in generation.operator_counts:
        print(f"{operator:<13} {count:>6} {count / operator_nodes:>9.3f}")

    if domain is DomainKind.SWPC:
        print(
            f"operator_nodes={operator_nodes} "
            "canonical_operator_subset=N/A"
        )
        return

    noncanonical = tuple(
        (
            operator,
            count,
        )
        for operator, count in generation.operator_counts
        if (
            operator in SWWC_OPERATORS
            and operator not in CANONICAL_OPERATORS
        )
    )

    noncanonical_nodes = sum(count for _, count in noncanonical)

    print(f"operator_nodes={operator_nodes} noncanonical_nodes={noncanonical_nodes}")

    if noncanonical:
        description = ",".join(f"{operator}={count}" for operator, count in noncanonical)

        print(f"noncanonical={description}")
    else:
        print("noncanonical=none")


def _print_mseq_diagnostics(
    results: Sequence[PairedLevelResult],
) -> None:
    print("\nMSEQ RECONSTRUCTION DIAGNOSTICS")
    print(
        "time  gold  masked  recovered  "
        "false_positive  word_exact"
    )

    for result in results:
        stats = result.mseq_diagnostics

        if stats is None:
            continue

        recovery = (
            f"{stats.recovered}/{stats.masked}"
            if stats.masked
            else "N/A"
        )

        exact = (
            f"{stats.words_exact}/{stats.words_with_mseq}"
            if stats.words_with_mseq
            else "N/A"
        )

        print(
            f"{result.time:4.1f}  "
            f"{stats.gold:4d}  "
            f"{stats.masked:6d}  "
            f"{recovery:>9}  "
            f"{stats.false_positive:14d}  "
            f"{exact:>10}"
        )


def _print_reconstruction_examples(
    results: Sequence[PairedLevelResult],
) -> None:
    if not results:
        return

    target = min(
        results,
        key=lambda result: abs(result.time - 0.5),
    )

    if not target.error_examples:
        print(f"\nRECONSTRUCTION ERROR EXAMPLES t={target.time:.1f}")

        print("none")

        return

    print(f"\nRECONSTRUCTION ERROR EXAMPLES t={target.time:.1f}")

    for index, example in enumerate(
        target.error_examples,
        start=1,
    ):
        print(
            f"\n[{index}] "
            f"word={example.word} "
            f"exact={example.exact} "
            f"struct="
            f"{example.structural_match} "
            f"supported="
            f"{example.supported_valid} "
            f"canonical="
            f"{example.canonical_valid}"
        )

        print("gold : " + " ".join(example.gold))

        print("noisy: " + " ".join(example.noisy))

        print("pred : " + " ".join(example.prediction))


@torch.no_grad()
def _evaluate_paired_level(
    *,
    examples: Sequence[GoldExample],
    is_novel: tuple[bool, ...],
    model: nn.Module,
    vocabulary: ModelVocabulary,
    forward_process: MaskForwardProcess,
    time: float,
    seed: int,
    batch_size: int,
    max_len: int,
    example_count: int,
    device: torch.device,
) -> PairedLevelResult:
    candidate_ids = torch.tensor(
        clean_candidate_ids(vocabulary),
        dtype=torch.long,
        device=device,
    )

    generator = torch.Generator(device=device)

    generator.manual_seed(seed)

    predictions = []
    references = []

    masked_count = 0
    active_count = 0
    masked_correct = 0

    structural_correct = 0
    supported_valid_count = 0
    canonical_valid_count = 0

    error_examples = []

    mseq_gold = 0
    mseq_masked = 0
    mseq_recovered = 0
    mseq_false_positive = 0
    mseq_words = 0
    mseq_words_exact = 0

    for start in range(
        0,
        len(examples),
        batch_size,
    ):
        chunk = examples[start : start + batch_size]

        batch = build_training_batch(
            chunk,
            vocabulary=vocabulary,
            max_len=max_len,
            device=device,
        )

        t = torch.full(
            (batch.x0.shape[0],),
            time,
            dtype=torch.float32,
            device=device,
        )

        noisy = forward_process.sample(
            batch.x0,
            t,
            generator=generator,
        )

        depth_ids = noisy_depth_ids(
            batch.depths,
            noisy.masked_positions,
        )

        log_scores = model(
            noisy.x_t,
            t,
            depth_ids,
        )

        candidate_scores = log_scores.index_select(
            dim=-1,
            index=candidate_ids,
        )

        predicted_candidates = candidate_scores.argmax(dim=-1)

        predicted_ids = candidate_ids[predicted_candidates]

        reconstructed = torch.where(
            noisy.masked_positions,
            predicted_ids,
            batch.x0,
        )

        masked_count += int(noisy.masked_positions.sum().item())

        active_count += int(batch.attention_mask.sum().item())

        masked_correct += int((noisy.masked_positions & (reconstructed == batch.x0)).sum().item())

        for row in range(batch.x0.shape[0]):
            active = batch.attention_mask[row]

            gold = tuple(vocabulary.decode(batch.x0[row][active].tolist()))

            noisy_tokens = tuple(vocabulary.decode(noisy.x_t[row][active].tolist()))

            prediction = tuple(vocabulary.decode(reconstructed[row][active].tolist()))

            references.append(gold)

            predictions.append(prediction)

            exact = sequence_exact_match(
                gold,
                prediction,
            )

            if vocabulary.domain is DomainKind.SWPC_SWWC:
                masked_flags = (
                    noisy.masked_positions[row][active]
                    .tolist()
                )

                gold_positions = [
                    index
                    for index, token in enumerate(gold)
                    if token == "MSEQ"
                ]

                mseq_gold += len(gold_positions)

                if gold_positions:
                    mseq_words += 1
                    mseq_words_exact += int(exact)

                for index, (reference, predicted, masked) in enumerate(
                    zip(gold, prediction, masked_flags, strict=True)
                ):
                    if reference == "MSEQ" and masked:
                        mseq_masked += 1
                        mseq_recovered += int(
                            predicted == "MSEQ"
                        )

                    elif (
                        reference != "MSEQ"
                        and masked
                        and predicted == "MSEQ"
                    ):
                        mseq_false_positive += 1

            structure_matches = structural_match(
                gold,
                prediction,
                domain=vocabulary.domain,
            )

            analysis = analyze_structure(
                prediction,
                domain=vocabulary.domain,
            )

            structural_correct += int(structure_matches)

            supported_valid_count += int(analysis.supported_valid)

            canonical_valid_count += int(analysis.canonical_valid)

            if not exact and len(error_examples) < example_count:
                error_examples.append(
                    ReconstructionExample(
                        word=(chunk[row].word),
                        gold=gold,
                        noisy=noisy_tokens,
                        prediction=(prediction),
                        exact=exact,
                        structural_match=(structure_matches),
                        supported_valid=(analysis.supported_valid),
                        canonical_valid=(analysis.canonical_valid),
                    )
                )

    sa = structural_accuracy(
        predictions,
        references,
    )

    sg = None

    if any(is_novel):
        sg = structural_generalization(
            predictions,
            references,
            is_novel,
        )

    total = len(references)

    breakdown = reconstruction_error_breakdown(
        references,
        predictions,
        vocabulary=vocabulary,
    )

    return PairedLevelResult(
        mseq_diagnostics=(
            MseqDiagnostics(
                gold=mseq_gold,
                masked=mseq_masked,
                recovered=mseq_recovered,
                false_positive=mseq_false_positive,
                words_with_mseq=mseq_words,
                words_exact=mseq_words_exact,
            )
            if vocabulary.domain is DomainKind.SWPC_SWWC
            else None
        ),
        time=time,
        sa=sa,
        sg=sg,
        sg_candidates=sum(is_novel),
        masked_fraction=(masked_count / active_count),
        masked_token_accuracy=(masked_correct / masked_count if masked_count else None),
        structural_match_rate=(structural_correct / total),
        supported_valid_rate=(supported_valid_count / total),
        canonical_valid_rate=(canonical_valid_count / total),
        error_breakdown=breakdown,
        error_examples=tuple(error_examples),
    )


def _novel_flags(
    examples: Sequence[GoldExample],
    profile: TrainingStructureProfile,
    *,
    domain: DomainKind,
) -> tuple[bool, ...]:
    flags = []

    for example in examples:
        observation = observe_structure(
            tokens=(example.sequence.tokens),
            depths=(example.sequence.depths),
            domain=domain,
        )

        novelty = classify_structural_novelty(
            observation,
            profile,
        )

        flags.append((novelty.novel_depth or novelty.novel_composition))

    return tuple(flags)


@torch.no_grad()
def _print_operator_depth_comparison(
    *,
    examples: Sequence[GoldExample],
    generation: GenerationResult,
) -> None:
    """Compare operator nesting depth in GOLD and GENERATED."""

    gold_counts: Counter[int] = Counter()

    for example in examples:
        tokens = tuple(example.sequence.tokens)

        tree = parse_combined(tokens[:-1])

        depth = operator_depth(tree)

        gold_counts[depth] += 1

    generated_counts = Counter(
        dict(generation.operator_depth_counts)
    )

    gold_total = len(examples)
    generated_valid = generation.supported_valid.correct

    if sum(generated_counts.values()) != generated_valid:
        raise ValueError(
            "generated depth count mismatch"
        )

    print("\nOPERATOR DEPTH — GOLD VS GENERATED")
    print(
        f"gold_total={gold_total} "
        f"generated_valid={generated_valid}"
    )

    print(
        "depth    gold             generated"
    )

    for depth in sorted(
        set(gold_counts) | set(generated_counts)
    ):
        gold = gold_counts[depth]
        generated = generated_counts[depth]

        gold_rate = gold / gold_total if gold_total else 0.0

        generated_rate = (
            generated / generated_valid
            if generated_valid
            else 0.0
        )

        print(
            f"{depth:5d} "
            f"{gold:5d} ({gold_rate:6.1%})   "
            f"{generated:5d} ({generated_rate:6.1%})"
        )

    gold_deep = sum(
        count
        for depth, count in gold_counts.items()
        if depth >= 3
    )

    generated_deep = sum(
        count
        for depth, count in generated_counts.items()
        if depth >= 3
    )

    print(
        "depth_ge_3 "
        f"gold={gold_deep}/{gold_total} "
        f"generated={generated_deep}/{generated_valid}"
    )

    print(
        "note=generated percentages exclude invalid samples"
    )


def _print_hierarchical_composition(
    *,
    examples: Sequence[GoldExample],
    generation: GenerationResult,
) -> None:
    """Compare structural levels in gold and generated examples."""

    generated = generation.hierarchical

    if generated is None:
        raise ValueError(
            "missing combined hierarchical diagnostics"
        )

    counts: Counter[str] = Counter()

    for example in examples:
        analysis = analyze_structure(
            tuple(example.sequence.tokens),
            domain=DomainKind.SWPC_SWWC,
        )

        if not analysis.supported_valid:
            raise ValueError(
                f"invalid gold structure: {example.word}"
            )

        category = classify_combined_operators(
            analysis.operators
        )

        counts[category] += 1

        mseq_count = analysis.operators.count("MSEQ")

        if mseq_count:
            counts["with_mseq"] += 1
            counts["mseq_occurrences"] += mseq_count

    gold = HierarchicalCompositionCounts(
        only_swpc=counts["only_swpc"],
        only_swwc=counts["only_swwc"],
        both=counts["both"],
        neither=counts["neither"],
        with_mseq=counts["with_mseq"],
        mseq_occurrences=counts["mseq_occurrences"],
    )

    gold_valid = len(examples)
    generated_valid = generation.supported_valid.correct
    generated_total = generation.supported_valid.total

    print("\nHIERARCHICAL COMPOSITION — GOLD VS GENERATED")
    print(
        f"gold_total={gold_valid} "
        f"generated_total={generated_total} "
        f"generated_valid={generated_valid} "
        f"generated_invalid={generated_total - generated_valid}"
    )

    print(
        "category             gold              generated"
    )

    for name in (
        "only_swpc",
        "only_swwc",
        "both",
        "neither",
        "with_mseq",
    ):
        gold_count = getattr(gold, name)
        generated_count = getattr(generated, name)

        gold_rate = (
            gold_count / gold_valid if gold_valid else 0.0
        )
        generated_rate = (
            generated_count / generated_valid
            if generated_valid else 0.0
        )

        print(
            f"{name:<18} "
            f"{gold_count:>4} ({gold_rate:>6.1%})   "
            f"{generated_count:>4} ({generated_rate:>6.1%})"
        )

    print(
        "mseq_occurrences "
        f"gold={gold.mseq_occurrences} "
        f"generated={generated.mseq_occurrences}"
    )

    print(
        "note=percentages use structurally valid "
        "sequences as denominator"
    )


def _evaluate_generation(
    *,
    examples: Sequence[GoldExample],
    model: nn.Module,
    vocabulary: ModelVocabulary,
    sampler: MaskReverseSampler,
    steps: int,
    seed: int,
    batch_size: int,
    max_len: int,
    device: torch.device,
) -> GenerationResult:
    supported_valid = 0
    canonical_valid = 0
    total = 0
    clipped = 0

    operator_counts: Counter[str] = Counter()
    hierarchy_counts: Counter[str] = Counter()
    depth_counts: Counter[int] = Counter()

    batch_index = 0

    for start in range(
        0,
        len(examples),
        batch_size,
    ):
        chunk = examples[start : start + batch_size]

        batch = build_training_batch(
            chunk,
            vocabulary=vocabulary,
            max_len=max_len,
            device=device,
        )

        result = evaluate_known_length_generation(
            model=model,
            attention_mask=(batch.attention_mask),
            vocabulary=vocabulary,
            sampler=sampler,
            config=(
                KnownLengthGenerationConfig(
                    steps=steps,
                    seed=(seed + batch_index),
                )
            ),
        )

        supported_valid += result.valid_count

        canonical_valid += result.canonical_valid_count

        total += result.sample_count

        clipped += result.clipped_reveal_probabilities

        operator_counts.update(dict(result.operator_counts))
        depth_counts.update(dict(result.operator_depth_counts))

        if result.hierarchical is not None:
            stats = result.hierarchical

            hierarchy_counts["only_swpc"] += stats.only_swpc
            hierarchy_counts["only_swwc"] += stats.only_swwc
            hierarchy_counts["both"] += stats.both
            hierarchy_counts["neither"] += stats.neither
            hierarchy_counts["with_mseq"] += stats.with_mseq
            hierarchy_counts["mseq_occurrences"] += stats.mseq_occurrences

        batch_index += 1

    sorted_operator_counts = tuple(
        sorted(
            operator_counts.items(),
            key=lambda item: (
                -item[1],
                item[0],
            ),
        )
    )

    hierarchical = None

    if vocabulary.domain is DomainKind.SWPC_SWWC:
        hierarchical = HierarchicalCompositionCounts(
            only_swpc=hierarchy_counts["only_swpc"],
            only_swwc=hierarchy_counts["only_swwc"],
            both=hierarchy_counts["both"],
            neither=hierarchy_counts["neither"],
            with_mseq=hierarchy_counts["with_mseq"],
            mseq_occurrences=hierarchy_counts["mseq_occurrences"],
        )

        classified = (
            hierarchical.only_swpc
            + hierarchical.only_swwc
            + hierarchical.both
            + hierarchical.neither
        )

        if classified != supported_valid:
            raise ValueError(
                "hierarchical generation totals do not match"
            )

    if vocabulary.domain is DomainKind.SWPC_SWWC:
        if sum(depth_counts.values()) != supported_valid:
            raise ValueError(
                "generation depth totals do not match"
            )

    return GenerationResult(
        hierarchical=hierarchical,
        operator_depth_counts=tuple(sorted(depth_counts.items())),
        svr=ProtocolRate(
            correct=canonical_valid,
            total=total,
        ),
        supported_valid=ProtocolRate(
            correct=supported_valid,
            total=total,
        ),
        supported_only=(supported_valid - canonical_valid),
        operator_counts=(sorted_operator_counts),
        clipped_reveal_probabilities=(clipped),
    )


def _status(
    value: float,
    target: float,
) -> str:
    return "PASS" if value > target else "FAIL"


def _resolve_device(
    requested: str,
) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")

    return torch.device(requested)


if __name__ == "__main__":
    main()
