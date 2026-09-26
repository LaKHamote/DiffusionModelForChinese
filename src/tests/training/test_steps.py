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
from src.training.batch import build_training_batch
from src.training.losses.score_entropy import (
    AbsorbingScoreEntropyLoss,
)
from src.training.steps import (
    EvaluationNoiseConfig,
    eval_step,
    train_step,
)


def make_components():
    examples = (
        GoldExample(
            word="计算",
            freq=1.0,
            sequence=ModelSequence(
                tokens=(
                    "CO-SYN",
                    "/",
                    "<",
                    "计",
                    ",",
                    "算",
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
        ),
        GoldExample(
            word="中国",
            freq=1.0,
            sequence=ModelSequence(
                tokens=(
                    "CO",
                    "/",
                    "<",
                    "中",
                    ",",
                    "国",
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
        ),
    )

    vocabulary = ModelVocabulary(
        morphemes=(
            "计",
            "算",
            "中",
            "国",
        )
    )

    batch = build_training_batch(
        examples,
        vocabulary=vocabulary,
        max_len=10,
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
            n_layers=2,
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
        batch,
        model,
        forward_process,
        loss_fn,
    )


def describe_train_step() -> None:

    def context_parameter_update() -> None:

        def it_updates_model_parameters() -> None:
            torch.manual_seed(42)

            (
                batch,
                model,
                forward_process,
                loss_fn,
            ) = make_components()

            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=1e-3,
            )

            time_sampler = UniformTimeSampler(
                epsilon=0.1,
            )

            generator = torch.Generator()
            generator.manual_seed(42)

            before = {
                name: parameter.detach().clone()
                for name, parameter
                in model.named_parameters()
            }

            result = train_step(
                model=model,
                batch=batch,
                optimizer=optimizer,
                time_sampler=time_sampler,
                forward_process=forward_process,
                loss_fn=loss_fn,
                generator=generator,
                max_grad_norm=1.0,
            )

            assert result.loss > 0
            assert 0 < result.mean_t < 1
            assert 0 <= result.masked_fraction <= 1
            assert result.grad_norm is not None

            assert any(
                not torch.equal(
                    before[name],
                    parameter,
                )
                for name, parameter
                in model.named_parameters()
            )

    def context_amp_autocast() -> None:

        def it_trains_under_bf16_autocast_on_cpu() -> None:
            torch.manual_seed(42)

            (
                batch,
                model,
                forward_process,
                loss_fn,
            ) = make_components()

            optimizer = torch.optim.AdamW(
                model.parameters(),
                lr=1e-3,
            )

            time_sampler = UniformTimeSampler(
                epsilon=0.1,
            )

            generator = torch.Generator()
            generator.manual_seed(42)

            result = train_step(
                model=model,
                batch=batch,
                optimizer=optimizer,
                time_sampler=time_sampler,
                forward_process=forward_process,
                loss_fn=loss_fn,
                generator=generator,
                max_grad_norm=1.0,
                autocast_dtype=torch.bfloat16,
            )

            assert result.loss > 0
            assert result.grad_norm is not None


def describe_eval_step() -> None:

    def context_deterministic_validation() -> None:

        def it_returns_the_same_result_for_the_same_model_and_seed() -> None:
            torch.manual_seed(42)

            (
                batch,
                model,
                forward_process,
                loss_fn,
            ) = make_components()

            config = EvaluationNoiseConfig(
                times=(
                    0.2,
                    0.5,
                    0.8,
                ),
                seed=123,
            )

            first = eval_step(
                model=model,
                batch=batch,
                forward_process=forward_process,
                loss_fn=loss_fn,
                config=config,
            )

            second = eval_step(
                model=model,
                batch=batch,
                forward_process=forward_process,
                loss_fn=loss_fn,
                config=config,
            )

            assert first == second

        def it_reports_each_noise_level_separately() -> None:
            (
                batch,
                model,
                forward_process,
                loss_fn,
            ) = make_components()

            result = eval_step(
                model=model,
                batch=batch,
                forward_process=forward_process,
                loss_fn=loss_fn,
                config=EvaluationNoiseConfig(
                    times=(
                        0.2,
                        0.5,
                        0.8,
                    ),
                    seed=42,
                ),
            )

            assert tuple(
                time
                for time, _
                in result.losses_by_time
            ) == (
                0.2,
                0.5,
                0.8,
            )

        def it_does_not_modify_model_parameters() -> None:
            (
                batch,
                model,
                forward_process,
                loss_fn,
            ) = make_components()

            before = {
                name: parameter.detach().clone()
                for name, parameter
                in model.named_parameters()
            }

            eval_step(
                model=model,
                batch=batch,
                forward_process=forward_process,
                loss_fn=loss_fn,
                config=EvaluationNoiseConfig(),
            )

            assert all(
                torch.equal(
                    before[name],
                    parameter,
                )
                for name, parameter
                in model.named_parameters()
            )

        def it_restores_training_mode() -> None:
            (
                batch,
                model,
                forward_process,
                loss_fn,
            ) = make_components()

            model.train()

            eval_step(
                model=model,
                batch=batch,
                forward_process=forward_process,
                loss_fn=loss_fn,
                config=EvaluationNoiseConfig(),
            )

            assert model.training
