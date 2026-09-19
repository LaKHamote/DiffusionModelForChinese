import argparse
import random
from pathlib import Path
from typing import Sequence

import torch

from src.data.dataset import load_gold_dataset
from src.data.morphemes import build_morpheme_inventory
from src.data.records import GoldExample
from src.diffusion.forward import MaskForwardProcess
from src.diffusion.sampler import MaskReverseSampler
from src.diffusion.schedule import LinearMaskSchedule
from src.diffusion.time import UniformTimeSampler
from src.encoding.candidates import clean_candidate_ids
from src.encoding.vocabulary import ModelVocabulary
from src.evaluation.generation import (
    KnownLengthGenerationConfig,
    evaluate_known_length_generation,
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
    load_checkpoint,
    save_checkpoint,
)
from src.training.config import (
    ExperimentConfig,
    load_experiment_config,
)
from src.training.losses.score_entropy import (
    AbsorbingScoreEntropyLoss,
)
from src.training.run import (
    StructuralEvaluation,
    best_structural_evaluation,
    prepare_run_directory,
    read_structural_history,
    write_history,
    write_structural_history,
)
from src.training.trainer import (
    TrainingHistory,
    fit,
    total_optimizer_steps,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train SWWC discrete diffusion."
    )

    parser.add_argument(
        "config",
        type=Path,
    )

    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    args = parser.parse_args()

    config = load_experiment_config(
        args.config
    )

    device = _resolve_device(
        config.run.device
    )

    _seed_global(
        config.run.seed
    )

    train_examples = load_gold_dataset(
        config.data.train_path
    )

    valid_examples = load_gold_dataset(
        config.data.valid_path
    )

    test_examples = load_gold_dataset(
        config.data.test_path
    )

    morphemes = build_morpheme_inventory(
        (
            *train_examples,
            *valid_examples,
            *test_examples,
        )
    )

    vocabulary = ModelVocabulary(
        morphemes=morphemes
    )

    candidate_ids = clean_candidate_ids(
        vocabulary
    )

    schedule = LinearMaskSchedule(
        epsilon=config.time_epsilon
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
        schedule=schedule,
    ).to(device)

    parameter_count = (
        count_trainable_parameters(
            model
        )
    )

    optimizer_steps = total_optimizer_steps(
        example_count=len(
            train_examples
        ),
        config=config.trainer,
    )

    _print_preflight(
        config=config,
        device=device,
        train_count=len(
            train_examples
        ),
        valid_count=len(
            valid_examples
        ),
        test_count=len(
            test_examples
        ),
        vocabulary=vocabulary,
        parameter_count=parameter_count,
        optimizer_steps=optimizer_steps,
    )

    if args.dry_run:
        return

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.optimizer.learning_rate,
        weight_decay=(
            config.optimizer.weight_decay
        ),
    )

    scheduler = (
        torch.optim.lr_scheduler
        .CosineAnnealingLR(
            optimizer,
            T_max=optimizer_steps,
        )
    )

    time_sampler = UniformTimeSampler(
        epsilon=config.time_epsilon
    )

    forward_process = MaskForwardProcess(
        schedule=schedule,
        mask_id=vocabulary.mask_id,
        pad_id=vocabulary.pad_id,
    )

    reverse_sampler = MaskReverseSampler(
        schedule=schedule,
        vocab_size=len(vocabulary),
        candidate_ids=candidate_ids,
        mask_id=vocabulary.mask_id,
        pad_id=vocabulary.pad_id,
        sampling_epsilon=(
            config.time_epsilon
        ),
    )

    loss_fn = AbsorbingScoreEntropyLoss(
        schedule=schedule,
        vocab_size=len(vocabulary),
        candidate_ids=candidate_ids,
    ).to(device)

    noise_generator = torch.Generator(
        device=device
    )

    noise_generator.manual_seed(
        config.trainer.noise_seed
    )

    run_dir = (
        args.run_dir
        if args.run_dir is not None
        else config.run.directory
    )

    run_dir = prepare_run_directory(
        run_dir=run_dir,
        config_path=args.config,
        resume=args.resume is not None,
    )

    structural_history_path = (
        run_dir
        / "structural_history.json"
    )

    structural_history = list(
        read_structural_history(
            structural_history_path
        )
    )

    initial_history = None
    loaded = None

    if args.resume is not None:
        loaded = load_checkpoint(
            args.resume,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            vocabulary=vocabulary,
            noise_generator=noise_generator,
            restore_rng=True,
            map_location=device,
        )

        _validate_resume(
            loaded=loaded,
            config=config,
            model_config=model_config,
        )

        if structural_history:
            last_structural_epoch = (
                structural_history[
                    -1
                ].epoch
            )

            if (
                last_structural_epoch
                > loaded.epoch
            ):
                raise RuntimeError(
                    "structural history extends "
                    "beyond the resume checkpoint; "
                    "use a fresh --run-dir"
                )

        initial_history = (
            loaded.history
        )

        print(
            f"resuming from epoch "
            f"{loaded.epoch}"
        )

    def save(
        path: Path,
        history: TrainingHistory,
    ) -> None:
        save_checkpoint(
            path,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            vocabulary=vocabulary,
            history=history,
            model_config=model_config,
            trainer_config=config.trainer,
            evaluation_config=(
                config.evaluation
            ),
            time_epsilon=(
                config.time_epsilon
            ),
            noise_generator=(
                noise_generator
            ),
        )

    def evaluate_structural(
        history: TrainingHistory,
    ) -> StructuralEvaluation:
        current_epoch = (
            history
            .epochs[-1]
            .epoch
        )

        previous_best = (
            best_structural_evaluation(
                structural_history
            )
        )

        evaluation = (
            _evaluate_validation_generation(
                epoch=current_epoch,
                examples=valid_examples,
                model=model,
                vocabulary=vocabulary,
                sampler=reverse_sampler,
                max_len=(
                    config.trainer.max_len
                ),
                steps=(
                    config.checkpoint
                    .generation_steps
                ),
                batch_size=(
                    config.checkpoint
                    .generation_batch_size
                ),
                seed=(
                    config.evaluation.seed
                ),
            )
        )

        structural_history.append(
            evaluation
        )

        write_structural_history(
            structural_history_path,
            structural_history,
        )

        if (
            previous_best is None
            or evaluation.valid_sv
            > previous_best.valid_sv
        ):
            save(
                run_dir / "best_sv.pt",
                history,
            )

        return evaluation

    if (
        loaded is not None
        and _should_evaluate_structural(
            epoch=loaded.epoch,
            config=config,
        )
        and not any(
            evaluation.epoch
            == loaded.epoch
            for evaluation
            in structural_history
        )
    ):
        evaluation = evaluate_structural(
            loaded.history
        )

        print(
            f"structural catch-up "
            f"epoch={evaluation.epoch:03d} "
            f"valid_sv="
            f"{evaluation.valid_sv:.3f} "
            f"valid="
            f"{evaluation.valid_count}/"
            f"{evaluation.sample_count} "
            f"clipped="
            f"{evaluation.clipped_reveal_probabilities}"
        )

    def on_epoch_end(
        history: TrainingHistory,
    ) -> None:
        current = (
            history.epochs[
                -1
            ]
        )

        save(
            run_dir / "last.pt",
            history,
        )

        if (
            history.best_epoch
            == current.epoch
        ):
            save(
                run_dir
                / "best_loss.pt",
                history,
            )

        write_history(
            run_dir
            / "history.json",
            history,
        )

        structural = None

        if _should_evaluate_structural(
            epoch=current.epoch,
            config=config,
        ):
            structural = (
                evaluate_structural(
                    history
                )
            )

        noise_losses = " ".join(
            f"t={time:.1f}:{loss:.4f}"
            for time, loss
            in current.valid_losses_by_time
        )

        line = (
            f"epoch={current.epoch:03d} "
            f"train={current.train_loss:.4f} "
            f"valid={current.valid_loss:.4f} "
            f"{noise_losses} "
            f"lr={current.learning_rate:.6g}"
        )

        if structural is not None:
            line += (
                f" valid_sv="
                f"{structural.valid_sv:.3f}"
                f" clipped="
                f"{structural.clipped_reveal_probabilities}"
            )

        print(
            line
        )

    history = fit(
        model=model,
        vocabulary=vocabulary,
        train_examples=train_examples,
        valid_examples=valid_examples,
        optimizer=optimizer,
        scheduler=scheduler,
        time_sampler=time_sampler,
        forward_process=forward_process,
        loss_fn=loss_fn,
        config=config.trainer,
        evaluation_config=(
            config.evaluation
        ),
        noise_generator=noise_generator,
        initial_history=initial_history,
        on_epoch_end=on_epoch_end,
    )

    best_structural = (
        best_structural_evaluation(
            structural_history
        )
    )

    print(
        f"best_loss_epoch="
        f"{history.best_epoch} "
        f"best_valid_loss="
        f"{history.best_valid_loss:.4f}"
    )

    if best_structural is not None:
        print(
            f"best_sv_epoch="
            f"{best_structural.epoch} "
            f"best_valid_sv="
            f"{best_structural.valid_sv:.3f}"
        )


def _evaluate_validation_generation(
    *,
    epoch: int,
    examples: Sequence[
        GoldExample
    ],
    model,
    vocabulary: ModelVocabulary,
    sampler: MaskReverseSampler,
    max_len: int,
    steps: int,
    batch_size: int,
    seed: int,
) -> StructuralEvaluation:
    device = next(
        model.parameters()
    ).device

    sample_count = 0
    valid_count = 0
    clipped = 0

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

        sample_count += (
            result.sample_count
        )

        valid_count += (
            result.valid_count
        )

        clipped += (
            result
            .clipped_reveal_probabilities
        )

    return StructuralEvaluation(
        epoch=epoch,
        sample_count=sample_count,
        valid_count=valid_count,
        valid_sv=(
            valid_count
            / sample_count
        ),
        clipped_reveal_probabilities=(
            clipped
        ),
    )


def _should_evaluate_structural(
    *,
    epoch: int,
    config: ExperimentConfig,
) -> bool:
    return (
        epoch
        % config.checkpoint.generation_interval
        == 0
        or epoch
        == config.trainer.epochs
    )


def _batches(
    examples: Sequence[
        GoldExample
    ],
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
                start
                + batch_size
            ]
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
            "CUDA was requested but is unavailable"
        )

    return torch.device(
        requested
    )


def _seed_global(
    seed: int,
) -> None:
    random.seed(
        seed
    )

    torch.manual_seed(
        seed
    )

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(
            seed
        )


def _validate_resume(
    *,
    loaded,
    config: ExperimentConfig,
    model_config,
) -> None:
    if (
        loaded.model_config
        != model_config
    ):
        raise RuntimeError(
            "resume model configuration mismatch"
        )

    if (
        loaded.trainer_config
        != config.trainer
    ):
        raise RuntimeError(
            "resume training configuration mismatch"
        )

    if (
        loaded.evaluation_config
        != config.evaluation
    ):
        raise RuntimeError(
            "resume evaluation configuration mismatch"
        )

    if (
        loaded.time_epsilon
        != config.time_epsilon
    ):
        raise RuntimeError(
            "resume diffusion epsilon mismatch"
        )


def _print_preflight(
    *,
    config: ExperimentConfig,
    device: torch.device,
    train_count: int,
    valid_count: int,
    test_count: int,
    vocabulary: ModelVocabulary,
    parameter_count: int,
    optimizer_steps: int,
) -> None:
    print(
        f"device={device}"
    )

    print(
        f"examples="
        f"{train_count}/"
        f"{valid_count}/"
        f"{test_count}"
    )

    print(
        f"morphemes="
        f"{len(vocabulary.morphemes)} "
        f"vocab="
        f"{len(vocabulary)}"
    )

    print(
        f"parameters="
        f"{parameter_count:,} "
        f"({parameter_count / 1_000_000:.2f}M)"
    )

    print(
        f"epochs="
        f"{config.trainer.epochs} "
        f"batch_size="
        f"{config.trainer.batch_size} "
        f"optimizer_steps="
        f"{optimizer_steps}"
    )

    print(
        f"structural_eval="
        f"every "
        f"{config.checkpoint.generation_interval} "
        f"epochs, "
        f"{config.checkpoint.generation_steps} "
        f"steps"
    )


if __name__ == "__main__":
    main()
