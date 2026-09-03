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
    fit,
    total_optimizer_steps,
)


def make_example(
    word: str,
    left: str,
    right: str,
):
    return GoldExample(
        word=word,
        freq=1.0,
        sequence=ModelSequence(
            tokens=(
                "CO",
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


def make_components(
    *,
    epochs: int,
):
    examples = (
        make_example(
            "中国",
            "中",
            "国",
        ),
        make_example(
            "大小",
            "大",
            "小",
        ),
        make_example(
            "学习",
            "学",
            "习",
        ),
        make_example(
            "多少",
            "多",
            "少",
        ),
    )

    vocabulary = ModelVocabulary(
        morphemes=(
            "中",
            "国",
            "大",
            "小",
            "学",
            "习",
            "多",
            "少",
        )
    )

    schedule = LinearMaskSchedule()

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

    model = ScoreTransformer(
        model_config
    )

    config = TrainerConfig(
        epochs=epochs,
        batch_size=2,
        max_len=10,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
    )

    scheduler = (
        torch.optim.lr_scheduler
        .CosineAnnealingLR(
            optimizer,
            T_max=total_optimizer_steps(
                example_count=len(
                    examples
                ),
                config=config,
            ),
        )
    )

    forward_process = MaskForwardProcess(
        schedule=schedule,
        mask_id=vocabulary.mask_id,
        pad_id=vocabulary.pad_id,
    )

    loss_fn = AbsorbingScoreEntropyLoss(
        schedule=schedule,
        vocab_size=len(vocabulary),
        candidate_ids=clean_candidate_ids(
            vocabulary
        ),
    )

    return (
        examples,
        vocabulary,
        model_config,
        model,
        config,
        optimizer,
        scheduler,
        forward_process,
        loss_fn,
    )


def describe_training_resume() -> None:

    def context_existing_history() -> None:

        def it_continues_after_the_last_completed_epoch() -> None:
            torch.manual_seed(42)

            (
                examples,
                vocabulary,
                _,
                model,
                first_config,
                optimizer,
                _,
                forward_process,
                loss_fn,
            ) = make_components(
                epochs=1
            )

            noise_generator = (
                torch.Generator()
            )
            noise_generator.manual_seed(
                123
            )

            first_history = fit(
                model=model,
                vocabulary=vocabulary,
                train_examples=examples,
                valid_examples=examples[:2],
                optimizer=optimizer,
                time_sampler=UniformTimeSampler(
                    epsilon=0.1,
                ),
                forward_process=forward_process,
                loss_fn=loss_fn,
                config=first_config,
                evaluation_config=(
                    EvaluationNoiseConfig()
                ),
                noise_generator=(
                    noise_generator
                ),
            )

            second_config = TrainerConfig(
                epochs=3,
                batch_size=2,
                max_len=10,
            )

            second_history = fit(
                model=model,
                vocabulary=vocabulary,
                train_examples=examples,
                valid_examples=examples[:2],
                optimizer=optimizer,
                time_sampler=UniformTimeSampler(
                    epsilon=0.1,
                ),
                forward_process=forward_process,
                loss_fn=loss_fn,
                config=second_config,
                evaluation_config=(
                    EvaluationNoiseConfig()
                ),
                noise_generator=(
                    noise_generator
                ),
                initial_history=(
                    first_history
                ),
            )

            assert tuple(
                epoch.epoch
                for epoch
                in second_history.epochs
            ) == (
                1,
                2,
                3,
            )

        def it_does_nothing_when_target_epoch_is_already_complete() -> None:
            torch.manual_seed(42)

            (
                examples,
                vocabulary,
                _,
                model,
                config,
                optimizer,
                _,
                forward_process,
                loss_fn,
            ) = make_components(
                epochs=1
            )

            history = fit(
                model=model,
                vocabulary=vocabulary,
                train_examples=examples,
                valid_examples=examples[:2],
                optimizer=optimizer,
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

            resumed = fit(
                model=model,
                vocabulary=vocabulary,
                train_examples=examples,
                valid_examples=examples[:2],
                optimizer=optimizer,
                time_sampler=UniformTimeSampler(
                    epsilon=0.1,
                ),
                forward_process=forward_process,
                loss_fn=loss_fn,
                config=config,
                evaluation_config=(
                    EvaluationNoiseConfig()
                ),
                initial_history=history,
            )

            assert resumed == history

    def context_epoch_callback() -> None:

        def it_receives_cumulative_history_after_every_epoch() -> None:
            torch.manual_seed(42)

            (
                examples,
                vocabulary,
                _,
                model,
                config,
                optimizer,
                _,
                forward_process,
                loss_fn,
            ) = make_components(
                epochs=3
            )

            observed = []

            fit(
                model=model,
                vocabulary=vocabulary,
                train_examples=examples,
                valid_examples=examples[:2],
                optimizer=optimizer,
                time_sampler=UniformTimeSampler(
                    epsilon=0.1,
                ),
                forward_process=forward_process,
                loss_fn=loss_fn,
                config=config,
                evaluation_config=(
                    EvaluationNoiseConfig()
                ),
                on_epoch_end=lambda history: (
                    observed.append(
                        len(history.epochs)
                    )
                ),
            )

            assert observed == [
                1,
                2,
                3,
            ]
