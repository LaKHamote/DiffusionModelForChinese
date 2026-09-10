import math

import pytest
import torch

from src.data.records import GoldExample
from src.diffusion.forward import MaskForwardProcess
from src.diffusion.schedule import LinearMaskSchedule
from src.diffusion.time import UniformTimeSampler
from src.encoding.candidates import clean_candidate_ids
from src.encoding.sequence import ModelSequence
from src.encoding.vocabulary import ModelVocabulary
from src.models.transformer import (
    ScoreTransformer,
    TransformerConfig,
)
from src.training.losses.score_entropy import (
    AbsorbingScoreEntropyLoss,
)
from src.training.steps import EvaluationNoiseConfig
from src.training.trainer import (
    TrainerConfig,
    TrainerError,
    fit,
    total_optimizer_steps,
)


def make_example(
    *,
    word: str,
    operator: str,
    left: str,
    right: str,
) -> GoldExample:
    return GoldExample(
        word=word,
        freq=1.0,
        sequence=ModelSequence(
            tokens=(
                operator,
                "/",
                "<",
                left,
                ",",
                right,
                ">",
                "END",
            ),
            depths=(
                0,
                0,
                0,
                1,
                0,
                1,
                0,
                0,
            ),
        ),
    )


def make_components():
    train_examples = (
        make_example(
            word="计算",
            operator="CO-SYN",
            left="计",
            right="算",
        ),
        make_example(
            word="中国",
            operator="CO",
            left="中",
            right="国",
        ),
        make_example(
            word="大小",
            operator="CO-ANT",
            left="大",
            right="小",
        ),
        make_example(
            word="学习",
            operator="VO",
            left="学",
            right="习",
        ),
    )

    valid_examples = (
        make_example(
            word="计算",
            operator="CO-SYN",
            left="计",
            right="算",
        ),
        make_example(
            word="中国",
            operator="CO",
            left="中",
            right="国",
        ),
    )

    vocabulary = ModelVocabulary(
        morphemes=(
            "计",
            "算",
            "中",
            "国",
            "大",
            "小",
            "学",
            "习",
        )
    )

    schedule = LinearMaskSchedule()

    forward_process = MaskForwardProcess(
        schedule=schedule,
        mask_id=vocabulary.mask_id,
        pad_id=vocabulary.pad_id,
    )

    model = ScoreTransformer(
        TransformerConfig(
            vocab_size=len(vocabulary),
            pad_id=vocabulary.pad_id,
            max_len=10,
            d_model=32,
            n_heads=4,
            n_layers=1,
            ff_dim=64,
            dropout=0.0,
        )
    )

    loss_fn = AbsorbingScoreEntropyLoss(
        schedule=schedule,
        vocab_size=len(vocabulary),
        candidate_ids=clean_candidate_ids(
            vocabulary
        ),
    )

    return (
        train_examples,
        valid_examples,
        vocabulary,
        forward_process,
        model,
        loss_fn,
    )


def describe_trainer() -> None:

    def context_training_loop() -> None:

        def it_runs_multiple_epochs() -> None:
            torch.manual_seed(42)

            (
                train_examples,
                valid_examples,
                vocabulary,
                forward_process,
                model,
                loss_fn,
            ) = make_components()

            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=1e-3,
            )

            history = fit(
                model=model,
                vocabulary=vocabulary,
                train_examples=train_examples,
                valid_examples=valid_examples,
                optimizer=optimizer,
                time_sampler=UniformTimeSampler(
                    epsilon=0.1,
                ),
                forward_process=forward_process,
                loss_fn=loss_fn,
                config=TrainerConfig(
                    epochs=2,
                    batch_size=2,
                    max_len=10,
                ),
                evaluation_config=(
                    EvaluationNoiseConfig()
                ),
            )

            assert len(
                history.epochs
            ) == 2

            assert all(
                math.isfinite(
                    epoch.train_loss
                )
                for epoch in history.epochs
            )

            assert all(
                math.isfinite(
                    epoch.valid_loss
                )
                for epoch in history.epochs
            )

            assert history.best_epoch in (
                1,
                2,
            )

            assert history.best_valid_loss == min(
                epoch.valid_loss
                for epoch in history.epochs
            )

        def it_reports_each_validation_noise_level() -> None:
            torch.manual_seed(42)

            (
                train_examples,
                valid_examples,
                vocabulary,
                forward_process,
                model,
                loss_fn,
            ) = make_components()

            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=1e-3,
            )

            history = fit(
                model=model,
                vocabulary=vocabulary,
                train_examples=train_examples,
                valid_examples=valid_examples,
                optimizer=optimizer,
                time_sampler=UniformTimeSampler(
                    epsilon=0.1,
                ),
                forward_process=forward_process,
                loss_fn=loss_fn,
                config=TrainerConfig(
                    epochs=1,
                    batch_size=2,
                    max_len=10,
                ),
                evaluation_config=(
                    EvaluationNoiseConfig(
                        times=(
                            0.2,
                            0.5,
                            0.8,
                        )
                    )
                ),
            )

            assert tuple(
                time
                for time, _
                in history.epochs[
                    0
                ].valid_losses_by_time
            ) == (
                0.2,
                0.5,
                0.8,
            )

    def context_scheduler() -> None:

        def it_steps_once_per_optimizer_update() -> None:
            torch.manual_seed(42)

            (
                train_examples,
                valid_examples,
                vocabulary,
                forward_process,
                model,
                loss_fn,
            ) = make_components()

            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=1e-3,
            )

            config = TrainerConfig(
                epochs=2,
                batch_size=2,
                max_len=10,
            )

            steps = total_optimizer_steps(
                example_count=len(
                    train_examples
                ),
                config=config,
            )

            scheduler = (
                torch.optim.lr_scheduler
                .CosineAnnealingLR(
                    optimizer,
                    T_max=steps,
                )
            )

            history = fit(
                model=model,
                vocabulary=vocabulary,
                train_examples=train_examples,
                valid_examples=valid_examples,
                optimizer=optimizer,
                scheduler=scheduler,
                time_sampler=UniformTimeSampler(
                    epsilon=0.1,
                ),
                forward_process=forward_process,
                loss_fn=loss_fn,
                config=config,
                evaluation_config=(
                    EvaluationNoiseConfig()
                ),
            )

            assert steps == 4

            assert (
                history.epochs[-1]
                .learning_rate
                < history.epochs[0]
                .learning_rate
            )

            assert (
                history.epochs[-1]
                .learning_rate
                == pytest.approx(
                    0.0,
                    abs=1e-12,
                )
            )

    def context_optimizer_step_count() -> None:

        def it_accounts_for_partial_batches() -> None:
            config = TrainerConfig(
                epochs=3,
                batch_size=4,
                max_len=10,
            )

            assert total_optimizer_steps(
                example_count=10,
                config=config,
            ) == 9

    def context_invalid_dataset() -> None:

        def it_rejects_empty_training_data() -> None:
            (
                _,
                valid_examples,
                vocabulary,
                forward_process,
                model,
                loss_fn,
            ) = make_components()

            optimizer = torch.optim.AdamW(
                model.parameters(),
            )

            with pytest.raises(
                TrainerError
            ):
                fit(
                    model=model,
                    vocabulary=vocabulary,
                    train_examples=(),
                    valid_examples=valid_examples,
                    optimizer=optimizer,
                    time_sampler=UniformTimeSampler(
                        epsilon=0.1,
                    ),
                    forward_process=forward_process,
                    loss_fn=loss_fn,
                    config=TrainerConfig(
                        epochs=1,
                        batch_size=2,
                        max_len=10,
                    ),
                    evaluation_config=(
                        EvaluationNoiseConfig()
                    ),
                )
