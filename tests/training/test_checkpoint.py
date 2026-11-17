from pathlib import Path

import pytest
import torch

from src.encoding.fingerprint import vocabulary_fingerprint
from src.encoding.vocabulary import ModelVocabulary
from src.models.transformer import (
    ScoreTransformer,
    TransformerConfig,
)
from src.training.checkpoint import (
    CheckpointError,
    checkpoint_vocabulary,
    load_checkpoint,
    save_checkpoint,
)
from src.training.steps import EvaluationNoiseConfig
from src.training.trainer import (
    EpochMetrics,
    TrainerConfig,
    TrainingHistory,
)


def make_model_config() -> TransformerConfig:
    return TransformerConfig(
        vocab_size=40,
        pad_id=0,
        max_len=10,
        d_model=32,
        n_heads=4,
        n_layers=1,
        ff_dim=64,
        dropout=0.0,
    )


def make_history() -> TrainingHistory:
    epoch = EpochMetrics(
        epoch=1,
        train_loss=3.0,
        valid_loss=2.0,
        train_masked_fraction=0.5,
        valid_masked_fraction=0.5,
        valid_losses_by_time=(
            (0.2, 1.0),
            (0.5, 2.0),
            (0.8, 3.0),
        ),
        learning_rate=1e-3,
    )

    return TrainingHistory(
        epochs=(epoch,),
        best_epoch=1,
        best_valid_loss=2.0,
    )


def make_components():
    vocabulary = ModelVocabulary(
        morphemes=(
            "计",
            "算",
        )
    )

    model_config = TransformerConfig(
        vocab_size=len(vocabulary),
        pad_id=vocabulary.pad_id,
        max_len=10,
        d_model=32,
        n_heads=4,
        n_layers=1,
        ff_dim=64,
        dropout=0.0,
    )

    model = ScoreTransformer(model_config)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=10,
    )

    return (
        vocabulary,
        model_config,
        model,
        optimizer,
        scheduler,
    )


def save_test_checkpoint(
    path: Path,
):
    (
        vocabulary,
        model_config,
        model,
        optimizer,
        scheduler,
    ) = make_components()

    noise_generator = torch.Generator()
    noise_generator.manual_seed(456)

    save_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        scheduler=scheduler,
        vocabulary=vocabulary,
        history=make_history(),
        model_config=model_config,
        trainer_config=TrainerConfig(
            epochs=10,
            batch_size=2,
            max_len=10,
        ),
        evaluation_config=EvaluationNoiseConfig(),
        time_epsilon=0.1,
        noise_generator=noise_generator,
    )

    return (
        vocabulary,
        model_config,
        model,
        optimizer,
        scheduler,
        noise_generator,
    )


def describe_checkpoint() -> None:

    def context_round_trip() -> None:

        def it_restores_model_and_metadata(
            tmp_path,
        ) -> None:
            path = tmp_path / "checkpoint.pt"

            (
                vocabulary,
                model_config,
                saved_model,
                _,
                _,
                _,
            ) = save_test_checkpoint(path)

            new_model = ScoreTransformer(model_config)

            new_optimizer = torch.optim.AdamW(
                new_model.parameters(),
                lr=1e-3,
            )

            new_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                new_optimizer,
                T_max=10,
            )

            noise_generator = torch.Generator()

            loaded = load_checkpoint(
                path,
                model=new_model,
                optimizer=new_optimizer,
                scheduler=new_scheduler,
                vocabulary=vocabulary,
                noise_generator=noise_generator,
            )

            assert loaded.epoch == 1
            assert loaded.history.best_epoch == 1

            assert loaded.model_config == model_config

            for (
                saved_parameter,
                loaded_parameter,
            ) in zip(
                saved_model.parameters(),
                new_model.parameters(),
                strict=True,
            ):
                torch.testing.assert_close(
                    saved_parameter,
                    loaded_parameter,
                )

    def context_inference_load() -> None:

        def it_loads_without_restoring_training_state(
            tmp_path,
        ) -> None:
            path = tmp_path / "checkpoint.pt"

            (
                vocabulary,
                model_config,
                saved_model,
                _,
                _,
                _,
            ) = save_test_checkpoint(
                path
            )

            new_model = ScoreTransformer(
                model_config
            )

            loaded = load_checkpoint(
                path,
                model=new_model,
                vocabulary=vocabulary,
                restore_training_state=False,
                restore_rng=False,
            )

            assert loaded.epoch == 1

            for (
                saved_parameter,
                loaded_parameter,
            ) in zip(
                saved_model.parameters(),
                new_model.parameters(),
                strict=True,
            ):
                torch.testing.assert_close(
                    saved_parameter,
                    loaded_parameter,
                )

        def it_keeps_scheduler_restore_strict_by_default(
            tmp_path,
        ) -> None:
            path = tmp_path / "checkpoint.pt"

            (
                vocabulary,
                model_config,
                _,
                _,
                _,
                _,
            ) = save_test_checkpoint(
                path
            )

            model = ScoreTransformer(
                model_config
            )

            with pytest.raises(
                CheckpointError,
                match=(
                    "checkpoint contains scheduler "
                    "state but no scheduler was provided"
                ),
            ):
                load_checkpoint(
                    path,
                    model=model,
                    vocabulary=vocabulary,
                    restore_rng=False,
                )

    def context_vocabulary() -> None:

        def it_can_reconstruct_the_exact_vocabulary(
            tmp_path,
        ) -> None:
            path = tmp_path / "checkpoint.pt"

            (
                vocabulary,
                _,
                _,
                _,
                _,
                _,
            ) = save_test_checkpoint(path)

            reconstructed = checkpoint_vocabulary(path)

            assert reconstructed.tokens == vocabulary.tokens

            assert vocabulary_fingerprint(reconstructed) == vocabulary_fingerprint(vocabulary)

        def it_rejects_a_different_vocabulary(
            tmp_path,
        ) -> None:
            path = tmp_path / "checkpoint.pt"

            (
                _,
                model_config,
                _,
                _,
                _,
                _,
            ) = save_test_checkpoint(path)

            different = ModelVocabulary(
                morphemes=(
                    "算",
                    "计",
                )
            )

            model = ScoreTransformer(model_config)

            with pytest.raises(CheckpointError):
                load_checkpoint(
                    path,
                    model=model,
                    vocabulary=different,
                    restore_rng=False,
                )

    def context_rng_state() -> None:

        def it_restores_global_and_noise_rng(
            tmp_path,
        ) -> None:
            torch.manual_seed(123)

            path = tmp_path / "checkpoint.pt"

            (
                vocabulary,
                model_config,
                model,
                optimizer,
                scheduler,
            ) = make_components()

            noise_generator = torch.Generator()
            noise_generator.manual_seed(456)

            save_checkpoint(
                path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                vocabulary=vocabulary,
                history=make_history(),
                model_config=model_config,
                trainer_config=TrainerConfig(
                    epochs=10,
                    batch_size=2,
                    max_len=10,
                ),
                evaluation_config=EvaluationNoiseConfig(),
                time_epsilon=0.1,
                noise_generator=noise_generator,
            )

            expected_global = torch.rand(4)

            expected_noise = torch.rand(
                4,
                generator=noise_generator,
            )

            torch.rand(20)
            torch.rand(
                20,
                generator=noise_generator,
            )

            load_checkpoint(
                path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                vocabulary=vocabulary,
                noise_generator=noise_generator,
                restore_rng=True,
            )

            actual_global = torch.rand(4)

            actual_noise = torch.rand(
                4,
                generator=noise_generator,
            )

            torch.testing.assert_close(
                actual_global,
                expected_global,
            )

            torch.testing.assert_close(
                actual_noise,
                expected_noise,
            )
