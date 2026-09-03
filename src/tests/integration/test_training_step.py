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


def make_examples() -> tuple[GoldExample, ...]:
    return (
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
            word="计算机",
            freq=1.0,
            sequence=ModelSequence(
                tokens=(
                    "MH-CLS",
                    "/",
                    "<",
                    "计算",
                    ",",
                    "机",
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


def describe_single_training_step() -> None:

    def context_end_to_end_gradient_flow() -> None:

        def it_backpropagates_through_the_complete_pipeline() -> None:
            torch.manual_seed(42)

            examples = make_examples()

            vocabulary = ModelVocabulary(
                morphemes=(
                    "计",
                    "算",
                    "计算",
                    "机",
                )
            )

            max_len = 10

            batch = build_training_batch(
                examples,
                vocabulary=vocabulary,
                max_len=max_len,
            )

            schedule = LinearMaskSchedule()

            time_sampler = UniformTimeSampler(
                epsilon=0.1,
            )

            generator = torch.Generator()
            generator.manual_seed(42)

            t = time_sampler.sample(
                batch_size=batch.x0.shape[0],
                generator=generator,
            )

            forward_process = MaskForwardProcess(
                schedule=schedule,
                mask_id=vocabulary.mask_id,
                pad_id=vocabulary.pad_id,
            )

            noisy = forward_process.sample(
                batch.x0,
                t,
                generator=generator,
            )

            assert torch.any(
                noisy.masked_positions
            )

            model = ScoreTransformer(
                TransformerConfig(
                    vocab_size=len(vocabulary),
                    pad_id=vocabulary.pad_id,
                    max_len=max_len,
                    d_model=32,
                    n_heads=4,
                    n_layers=2,
                    ff_dim=64,
                    dropout=0.0,
                )
            )

            log_scores = model(
                noisy.x_t,
                t,
            )

            loss_fn = AbsorbingScoreEntropyLoss(
                schedule=schedule,
                vocab_size=len(vocabulary),
                candidate_ids=clean_candidate_ids(
                    vocabulary
                ),
            )

            loss = loss_fn(
                log_scores,
                batch.x0,
                noisy.masked_positions,
                t,
            )

            assert loss.ndim == 0
            assert torch.isfinite(loss)
            assert loss.item() > 0

            loss.backward()

            gradients = [
                parameter.grad
                for parameter in model.parameters()
                if parameter.requires_grad
                and parameter.grad is not None
            ]

            assert gradients

            assert all(
                torch.all(
                    torch.isfinite(gradient)
                )
                for gradient in gradients
            )

            assert any(
                torch.any(
                    gradient != 0
                )
                for gradient in gradients
            )
