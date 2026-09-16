import argparse
import math
from dataclasses import dataclass
from pathlib import Path

import torch

from src.data.dataset import load_gold_dataset
from src.diffusion.sampler import MaskReverseSampler
from src.diffusion.schedule import LinearMaskSchedule
from src.encoding.candidates import clean_candidate_ids
from src.encoding.vocabulary import ModelVocabulary
from src.inference.complete import (
    CompletionError,
    CompletionResult,
    complete_sequence,
)
from src.inference.generate import (
    GenerationInferenceResult,
    generate_known_length,
)
from src.inference.infill import (
    InfillError,
    InfillResult,
    infill_sequence,
)
from src.models.absorbing_score import (
    AbsorbingScoreModel,
)
from src.models.transformer import (
    ScoreTransformer,
)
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


@dataclass(frozen=True)
class Runtime:
    config: ExperimentConfig
    vocabulary: ModelVocabulary
    model: AbsorbingScoreModel
    sampler: MaskReverseSampler
    epoch: int
    device: torch.device


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Interactive-style inference "
            "for SWWC diffusion checkpoints."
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
        "--device",
        choices=(
            "auto",
            "cpu",
            "cuda",
        ),
        default=None,
    )

    subparsers = parser.add_subparsers(
        dest="command",
        required=True,
    )

    complete_parser = (
        subparsers.add_parser(
            "complete",
            help=(
                "Complete a partially masked "
                "SWWC sequence."
            ),
        )
    )

    complete_parser.add_argument(
        "expression",
        nargs="?",
        default=None,
    )

    complete_parser.add_argument(
        "--file",
        type=Path,
        default=None,
    )

    complete_parser.add_argument(
        "--t",
        default="auto",
    )

    complete_parser.add_argument(
        "--top-k",
        type=int,
        default=5,
    )

    complete_parser.add_argument(
        "--strategy",
        choices=(
            "argmax",
            "sample",
        ),
        default="argmax",
    )

    complete_parser.add_argument(
        "--seed",
        type=int,
        default=None,
    )

    # opcoes para infill
    infill_parser = (
        subparsers.add_parser(
            "infill",
            help=(
                "Infill the MASK positions of a "
                "partially known SWWC sequence via "
                "the full reverse diffusion process."
            ),
        )
    )

    infill_parser.add_argument(
        "expression",
        nargs="?",
        default=None,
    )

    infill_parser.add_argument(
        "--file",
        type=Path,
        default=None,
    )

    infill_parser.add_argument(
        "--samples",
        type=int,
        default=1,
    )

    infill_parser.add_argument(
        "--steps",
        type=int,
        default=None,
    )

    infill_parser.add_argument(
        "--seed",
        type=int,
        default=None,
    )

    generate_parser = (
        subparsers.add_parser(
            "generate",
            help=(
                "Generate from all MASK "
                "with a known active length."
            ),
        )
    )

    generate_parser.add_argument(
        "--length",
        type=int,
        required=True,
    )

    generate_parser.add_argument(
        "--samples",
        type=int,
        default=1,
    )

    generate_parser.add_argument(
        "--steps",
        type=int,
        default=None,
    )

    generate_parser.add_argument(
        "--seed",
        type=int,
        default=None,
    )

    generate_parser.add_argument(
        "--trace",
        action="store_true",
    )

    generate_parser.add_argument(
        "--trace-every",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    runtime = _load_runtime(
        checkpoint=args.checkpoint,
        config_path=args.config,
        requested_device=args.device,
    )

    print(
        f"checkpoint={args.checkpoint} "
        f"epoch={runtime.epoch} "
        f"device={runtime.device}"
    )

    if args.command == "complete":
        _run_complete(
            runtime=runtime,
            expression=args.expression,
            file=args.file,
            time_value=args.t,
            top_k=args.top_k,
            strategy=args.strategy,
            seed=(
                args.seed
                if args.seed is not None
                else runtime.config.evaluation.seed
            ),
        )

        return

    # similar ao generate, mas com infill
    if args.command == "infill":
        _run_infill(
            runtime=runtime,
            expression=args.expression,
            file=args.file,
            samples=args.samples,
            steps=(
                args.steps
                if args.steps is not None
                else (
                    runtime.config
                    .checkpoint
                    .generation_steps
                )
            ),
            seed=(
                args.seed
                if args.seed is not None
                else runtime.config.evaluation.seed
            ),
        )

        return

    _run_generate(
        runtime=runtime,
        length=args.length,
        samples=args.samples,
        steps=(
            args.steps
            if args.steps is not None
            else (
                runtime.config
                .checkpoint
                .generation_steps
            )
        ),
        seed=(
            args.seed
            if args.seed is not None
            else runtime.config.evaluation.seed
        ),
        trace=(
            args.trace
            or args.trace_every
            is not None
        ),
        trace_every=args.trace_every,
    )


def _run_complete(
    *,
    runtime: Runtime,
    expression: str | None,
    file: Path | None,
    time_value: str,
    top_k: int,
    strategy: str,
    seed: int,
) -> None:
    if (
        expression is None
        and file is None
    ):
        raise SystemExit(
            "complete requires either "
            "an expression or --file"
        )

    if (
        expression is not None
        and file is not None
    ):
        raise SystemExit(
            "use either an expression "
            "or --file, not both"
        )

    time = _parse_time(
        time_value
    )

    if expression is not None:
        expressions = (
            expression,
        )
    else:
        expressions = _read_expressions(
            file
        )

    for index, text in enumerate(
        expressions,
        start=1,
    ):
        tokens = tuple(
            text.split()
        )

        print(
            f"\n[{index}]"
        )

        try:
            result = complete_sequence(
                model=runtime.model,
                tokens=tokens,
                vocabulary=(
                    runtime.vocabulary
                ),
                time=time,
                top_k=top_k,
                strategy=strategy,
                seed=(
                    seed
                    + index
                    - 1
                ),
            )
        except (
            CompletionError,
            ValueError,
        ) as error:
            print(
                f"error: {error}"
            )
            continue

        _print_completion(
            result
        )


def _run_infill(
    *,
    runtime: Runtime,
    expression: str | None,
    file: Path | None,
    samples: int,
    steps: int,
    seed: int,
) -> None:
    if (expression is None and file is None):
        raise SystemExit(
            "infill requires either "
            "an expression or --file"
        )

    if (expression is not None and file is not None):
        raise SystemExit(
            "use either an expression "
            "or --file, not both"
        )

    if expression is not None:
        expressions = (expression, )
    else:
        expressions = _read_expressions(file)

    for index, text in enumerate(expressions, start=1):
        tokens = tuple(text.split())

        print(f"\n[{index}]")

        try:
            result = infill_sequence(
                model=runtime.model,
                tokens=tokens,
                vocabulary=(
                    runtime.vocabulary
                ),
                sampler=runtime.sampler,
                steps=steps,
                samples=samples,
                seed=(seed+index-1),
            )
        except (InfillError, ValueError) as error:
            print(f"error: {error}")
            continue

        _print_infill(
            result,
            steps=steps,
            seed=(seed+index-1)
        )


def _run_generate(
    *,
    runtime: Runtime,
    length: int,
    samples: int,
    steps: int,
    seed: int,
    trace: bool,
    trace_every: int | None,
) -> None:
    if (
        trace_every is not None
        and trace_every <= 0
    ):
        raise SystemExit(
            "--trace-every must be positive"
        )

    result = generate_known_length(
        model=runtime.model,
        vocabulary=runtime.vocabulary,
        sampler=runtime.sampler,
        length=length,
        samples=samples,
        steps=steps,
        seed=seed,
        return_trace=trace,
    )

    print(
        f"\nlength={length} "
        f"samples={samples} "
        f"steps={steps} "
        f"seed={seed} "
        f"clipped="
        f"{result.clipped_reveal_probabilities}"
    )

    for index, sample in enumerate(
        result.samples,
        start=1,
    ):
        print(
            f"\n[{index}] "
            f"supported_valid="
            f"{sample.supported_valid} "
            f"canonical_valid="
            f"{sample.canonical_valid}"
        )

        print(
            _format_tokens(
                sample.tokens
            )
        )

    if trace:
        print(
            "\nTRACE "
            "(sample 1)"
        )

        for item in _select_trace(
            result,
            steps=steps,
            every=trace_every,
        ):
            print(
                f"\nstep={item.step:03d} "
                f"t={item.time:.4f} "
                f"masks="
                f"{item.remaining_masks}"
            )

            print(
                _format_tokens(
                    item.tokens
                )
            )


def _print_completion(
    result: CompletionResult,
) -> None:
    print(
        f"t={result.time:.4f} "
        f"masks={result.mask_count}"
    )

    print(
        "input: "
        + _format_tokens(
            result.input_tokens
        )
    )

    print(
        "pred : "
        + _format_tokens(
            result.predicted_tokens
        )
    )

    print(
        f"supported_valid="
        f"{result.supported_valid} "
        f"canonical_valid="
        f"{result.canonical_valid}"
    )

    for prediction in (
        result.predictions
    ):
        print(
            f"\nMASK position "
            f"{prediction.position + 1}"
        )

        for rank, candidate in enumerate(
            prediction.candidates,
            start=1,
        ):
            print(
                f"  {rank:>2}. "
                f"{candidate.token:<12} "
                f"{candidate.probability:.4f}"
            )


def _print_infill(
    result: InfillResult,
    *,
    steps: int,
    seed: int,
) -> None:
    print(
        f"masks={result.mask_count} "
        f"steps={steps} "
        f"seed={seed}"
    )

    print("input: " + _format_tokens(result.input_tokens))

    for index, sample in enumerate(result.samples, start=1):
        print(
            f"\n[{index}] "
            f"supported_valid="
            f"{sample.supported_valid} "
            f"canonical_valid="
            f"{sample.canonical_valid}"
        )

        print(_format_tokens(sample.tokens))


def _select_trace(
    result: GenerationInferenceResult,
    *,
    steps: int,
    every: int | None,
):
    if every is not None:
        return tuple(
            item
            for item in result.trace
            if (
                item.step % every == 0
                or item.step == steps
            )
        )

    wanted = {
        round(
            fraction
            * steps
            / 5
        )
        for fraction in range(
            6
        )
    }

    return tuple(
        item
        for item in result.trace
        if item.step in wanted
    )


def _read_expressions(
    path: Path | None,
) -> tuple[str, ...]:
    if path is None:
        return ()

    if not path.is_file():
        raise SystemExit(
            f"file not found: {path}"
        )

    expressions = tuple(
        line
        for raw_line in (
            path.read_text(
                encoding="utf-8"
            )
            .splitlines()
        )
        if (
            (line := raw_line.strip())
            and not line.startswith(
                "#"
            )
        )
    )

    if not expressions:
        raise SystemExit(
            f"no expressions found in {path}"
        )

    return expressions


def _parse_time(
    value: str,
) -> float | None:
    if value == "auto":
        return None

    try:
        time = float(
            value
        )
    except ValueError as error:
        raise SystemExit(
            "--t must be 'auto' "
            "or a floating-point number"
        ) from error

    if (
        not math.isfinite(
            time
        )
        or not 0 < time < 1
    ):
        raise SystemExit(
            "--t must satisfy 0 < t < 1"
        )

    return time


def _load_runtime(
    *,
    checkpoint: Path,
    config_path: Path | None,
    requested_device: str | None,
) -> Runtime:
    if not checkpoint.is_file():
        raise FileNotFoundError(
            checkpoint
        )

    if config_path is None:
        config_path = (
            checkpoint.parent
            / "config.toml"
        )

    if not config_path.is_file():
        raise FileNotFoundError(
            config_path
        )

    config = load_experiment_config(
        config_path
    )

    device = _resolve_device(
        requested_device
        if requested_device is not None
        else config.run.device
    )

    vocabulary = checkpoint_vocabulary(
        checkpoint
    )

    candidate_ids = clean_candidate_ids(
        vocabulary
    )

    model_config = (
        config.model.build(
            vocab_size=len(
                vocabulary
            ),
            pad_id=(
                vocabulary.pad_id
            ),
        )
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
        lr=(
            config.optimizer
            .learning_rate
        ),
        weight_decay=(
            config.optimizer
            .weight_decay
        ),
    )

    scheduler = (
        torch.optim.lr_scheduler
        .CosineAnnealingLR(
            optimizer,
            T_max=(
                total_optimizer_steps(
                    example_count=len(
                        train_examples
                    ),
                    config=(
                        config.trainer
                    ),
                )
            ),
        )
    )

    loaded = load_checkpoint(
        checkpoint,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        vocabulary=vocabulary,
        restore_rng=False,
        map_location=device,
    )

    if loaded.model_config != model_config:
        raise RuntimeError(
            "checkpoint model "
            "configuration mismatch"
        )

    if (
        loaded.trainer_config
        != config.trainer
    ):
        raise RuntimeError(
            "checkpoint trainer "
            "configuration mismatch"
        )

    if (
        loaded.evaluation_config
        != config.evaluation
    ):
        raise RuntimeError(
            "checkpoint evaluation "
            "configuration mismatch"
        )

    schedule = LinearMaskSchedule()

    sampler = MaskReverseSampler(
        schedule=schedule,
        vocab_size=len(
            vocabulary
        ),
        candidate_ids=candidate_ids,
        mask_id=(
            vocabulary.mask_id
        ),
        pad_id=(
            vocabulary.pad_id
        ),
        sampling_epsilon=(
            config.time_epsilon
        ),
    )

    model.eval()

    return Runtime(
        config=config,
        vocabulary=vocabulary,
        model=model,
        sampler=sampler,
        epoch=loaded.epoch,
        device=device,
    )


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
            "CUDA was requested "
            "but is unavailable"
        )

    return torch.device(
        requested
    )


def _format_tokens(
    tokens: tuple[str, ...],
) -> str:
    return " ".join(
        tokens
    )


if __name__ == "__main__":
    main()
