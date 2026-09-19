import argparse
import random
from pathlib import Path

import torch

from src.data.dataset import load_gold_dataset
from src.data.morphemes import build_morpheme_inventory
from src.models.absorbing_score import (
    AbsorbingScoreModel,
)
from src.diffusion.forward import MaskForwardProcess
from src.diffusion.schedule import LinearMaskSchedule
from src.diffusion.time import UniformTimeSampler
from src.diffusion.sampler import MaskReverseSampler
from src.encoding.candidates import clean_candidate_ids
from src.encoding.vocabulary import ModelVocabulary
from src.evaluation.reconstruction import (
    ReconstructionConfig,
    ReconstructionResult,
    evaluate_reconstruction,
)
from src.evaluation.generation import (
    KnownLengthGenerationConfig,
    evaluate_known_length_generation,
)
from src.evaluation.score_calibration import (
    evaluate_score_calibration,
)
from src.models.transformer import (
    ScoreTransformer,
    count_trainable_parameters,
)
from src.training.batch import build_training_batch
from src.training.config import load_experiment_config
from src.training.losses.score_entropy import (
    AbsorbingScoreEntropyLoss,
)
from src.training.trainer import (
    TrainingHistory,
    fit,
    total_optimizer_steps,
)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Overfit a small deterministic subset "
            "to validate the training pipeline."
        )
    )

    parser.add_argument(
        "config",
        type=Path,
        nargs="?",
        default=Path("configs/smoke.toml"),
    )

    parser.add_argument(
        "--examples",
        type=int,
        default=64,
    )

    args = parser.parse_args()

    if args.examples <= 0:
        raise ValueError(
            "--examples must be positive"
        )

    config = load_experiment_config(
        args.config
    )

    device = _resolve_device(
        config.run.device
    )

    random.seed(
        config.run.seed
    )
    torch.manual_seed(
        config.run.seed
    )

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(
            config.run.seed
        )

    train = load_gold_dataset(
        config.data.train_path
    )

    valid = load_gold_dataset(
        config.data.valid_path
    )

    test = load_gold_dataset(
        config.data.test_path
    )

    if args.examples > len(train):
        raise ValueError(
            f"requested {args.examples} examples "
            f"but train contains only {len(train)}"
        )

    morphemes = build_morpheme_inventory(
        (
            *train,
            *valid,
            *test,
        )
    )

    vocabulary = ModelVocabulary(
        morphemes=morphemes
    )

    subset = tuple(
        random.Random(
            config.run.seed
        ).sample(
            train,
            args.examples,
        )
    )

    model_config = config.model.build(
        vocab_size=len(vocabulary),
        pad_id=vocabulary.pad_id,
    )

    candidate_ids = clean_candidate_ids(
        vocabulary
    )

    schedule = LinearMaskSchedule(
        epsilon=config.time_epsilon
    )

    backbone = ScoreTransformer(
        model_config
    )

    model = AbsorbingScoreModel(
        backbone=backbone,
        candidate_ids=candidate_ids,
        schedule=schedule,
    ).to(device)

    print(
        f"device={device} "
        f"examples={len(subset)} "
        f"vocab={len(vocabulary)} "
        f"parameters="
        f"{count_trainable_parameters(model):,}"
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
    )

    loss_fn = AbsorbingScoreEntropyLoss(
        schedule=schedule,
        vocab_size=len(vocabulary),
        candidate_ids=candidate_ids,
    ).to(device)

    reconstruction_batch = (
        build_training_batch(
            subset,
            vocabulary=vocabulary,
            max_len=config.trainer.max_len,
            device=device,
        )
    )

    reconstruction_config = (
        ReconstructionConfig(
            times=config.evaluation.times,
            seed=config.evaluation.seed,
        )
    )

    print("\nBEFORE")

    before = evaluate_reconstruction(
        model=model,
        x0=reconstruction_batch.x0,
        attention_mask=(
            reconstruction_batch
            .attention_mask
        ),
        vocabulary=vocabulary,
        forward_process=forward_process,
        config=reconstruction_config,
    )

    _print_reconstruction(
        before
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.optimizer.learning_rate,
        weight_decay=(
            config.optimizer.weight_decay
        ),
    )

    optimizer_steps = (
        total_optimizer_steps(
            example_count=len(subset),
            config=config.trainer,
        )
    )

    scheduler = (
        torch.optim.lr_scheduler
        .CosineAnnealingLR(
            optimizer,
            T_max=optimizer_steps,
        )
    )

    noise_generator = torch.Generator(
        device=device
    )

    noise_generator.manual_seed(
        config.trainer.noise_seed
    )

    time_sampler = UniformTimeSampler(
        epsilon=config.time_epsilon
    )

    def on_epoch_end(
        history: TrainingHistory,
    ) -> None:
        current = history.epochs[-1]

        if (
            current.epoch == 1
            or current.epoch % 10 == 0
            or current.epoch
            == config.trainer.epochs
        ):
            print(
                f"epoch={current.epoch:03d} "
                f"train={current.train_loss:.4f} "
                f"valid={current.valid_loss:.4f} "
                f"lr={current.learning_rate:.6g}"
            )

    history = fit(
        model=model,
        vocabulary=vocabulary,
        train_examples=subset,
        valid_examples=subset,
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
        on_epoch_end=on_epoch_end,
    )

    print("\nAFTER")

    after = evaluate_reconstruction(
        model=model,
        x0=reconstruction_batch.x0,
        attention_mask=(
            reconstruction_batch
            .attention_mask
        ),
        vocabulary=vocabulary,
        forward_process=forward_process,
        config=reconstruction_config,
    )

    _print_reconstruction(
        after
    )

    print("\nSCORE CALIBRATION")

    calibration = evaluate_score_calibration(
        model=model,
        x0=reconstruction_batch.x0,
        vocabulary=vocabulary,
        forward_process=forward_process,
        times=(
            0.2,
            0.5,
            0.8,
            0.9,
            0.95,
            0.99,
            0.999,
        ),
        seed=config.evaluation.seed,
    )

    print(
        "time   expected      mean        median      log-error"
    )

    for level in calibration.levels:
        print(
            f"{level.time:>5.3f}  "
            f"{level.expected_score_sum:10.5f}  "
            f"{level.mean_score_sum:10.5f}  "
            f"{level.median_score_sum:10.5f}  "
            f"{level.mean_log_error:9.3f}"
        )

    print(
        "\nREVERSE FROM ALL MASK "
        "(KNOWN LENGTH, 50 STEPS)"
    )

    reverse = evaluate_known_length_generation(
        model=model,
        attention_mask=(
            reconstruction_batch
            .attention_mask
        ),
        vocabulary=vocabulary,
        sampler=reverse_sampler,
        config=KnownLengthGenerationConfig(
            steps=50,
            seed=config.evaluation.seed,
        ),
    )

    print(
        f"valid={reverse.structural_validity:.3f} "
        f"clipped={reverse.clipped_reveal_probabilities}"
    )

    print("\nDELTA")

    for before_level, after_level in zip(
        before.levels,
        after.levels,
        strict=True,
    ):
        token_before = (
            before_level.masked_token_accuracy
            or 0.0
        )

        token_after = (
            after_level.masked_token_accuracy
            or 0.0
        )

        print(
            f"t={after_level.time:.1f} "
            f"token="
            f"{token_after - token_before:+.3f} "
            f"exact="
            f"{after_level.exact_sequence_accuracy - before_level.exact_sequence_accuracy:+.3f} "
            f"struct="
            f"{after_level.structural_accuracy - before_level.structural_accuracy:+.3f} "
            f"valid="
            f"{after_level.structural_validity - before_level.structural_validity:+.3f}"
        )

    print(
        "\n"
        f"best_epoch={history.best_epoch} "
        f"best_valid_loss="
        f"{history.best_valid_loss:.4f}"
    )


def _print_reconstruction(
    result: ReconstructionResult,
) -> None:
    print(
        "time  masked   token    exact    struct   valid"
    )

    for level in result.levels:
        token = (
            level.masked_token_accuracy
        )

        token_text = (
            f"{token:7.3f}"
            if token is not None
            else "    n/a"
        )

        print(
            f"{level.time:>4.1f}  "
            f"{level.masked_fraction:7.3f}  "
            f"{token_text}  "
            f"{level.exact_sequence_accuracy:7.3f}  "
            f"{level.structural_accuracy:7.3f}  "
            f"{level.structural_validity:7.3f}"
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


if __name__ == "__main__":
    main()
