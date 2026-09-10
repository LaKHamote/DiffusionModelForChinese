import torch
from torch import nn

from src.diffusion.forward import MaskForwardProcess
from src.diffusion.schedule import LinearMaskSchedule
from src.encoding.vocabulary import ModelVocabulary
from src.evaluation.reconstruction import (
    ReconstructionConfig,
    evaluate_reconstruction,
)


class OracleModel(nn.Module):
    def __init__(
        self,
        target: torch.Tensor,
        vocab_size: int,
    ) -> None:
        super().__init__()

        self.register_buffer(
            "target",
            target,
        )

        self.vocab_size = vocab_size

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        scores = torch.full(
            (
                *x_t.shape,
                self.vocab_size,
            ),
            -20.0,
            device=x_t.device,
        )

        scores.scatter_(
            dim=-1,
            index=self.target.unsqueeze(-1),
            value=20.0,
        )

        return scores


class EndModel(nn.Module):
    def __init__(
        self,
        *,
        vocab_size: int,
        end_id: int,
    ) -> None:
        super().__init__()

        self.vocab_size = vocab_size
        self.end_id = end_id

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        scores = torch.zeros(
            (
                *x_t.shape,
                self.vocab_size,
            ),
            device=x_t.device,
        )

        scores[
            ...,
            self.end_id,
        ] = 20.0

        return scores


def make_batch():
    vocabulary = ModelVocabulary(
        morphemes=(
            "计",
            "算",
            "计算",
            "机",
        )
    )

    first = vocabulary.encode(
        (
            "CO-SYN",
            "/",
            "<",
            "计",
            ",",
            "算",
            ">",
            "END",
            "PAD",
            "PAD",
        )
    )

    second = vocabulary.encode(
        (
            "MH-CLS",
            "/",
            "<",
            "计算",
            ",",
            "机",
            ">",
            "END",
            "PAD",
            "PAD",
        )
    )

    rows = (
        [first] * 16
        + [second] * 16
    )

    x0 = torch.tensor(
        rows,
        dtype=torch.long,
    )

    attention_mask = (
        x0 != vocabulary.pad_id
    )

    schedule = LinearMaskSchedule()

    forward_process = MaskForwardProcess(
        schedule=schedule,
        mask_id=vocabulary.mask_id,
        pad_id=vocabulary.pad_id,
    )

    return (
        vocabulary,
        x0,
        attention_mask,
        forward_process,
    )


def describe_reconstruction_evaluation() -> None:

    def context_oracle_model() -> None:

        def it_reconstructs_every_noise_level_perfectly() -> None:
            (
                vocabulary,
                x0,
                attention_mask,
                forward_process,
            ) = make_batch()

            model = OracleModel(
                target=x0,
                vocab_size=len(vocabulary),
            )

            result = evaluate_reconstruction(
                model=model,
                x0=x0,
                attention_mask=attention_mask,
                vocabulary=vocabulary,
                forward_process=forward_process,
                config=ReconstructionConfig(
                    times=(
                        0.2,
                        0.5,
                        0.8,
                    ),
                    seed=42,
                ),
            )

            assert len(result.levels) == 3

            for level in result.levels:
                assert (
                    level.masked_token_accuracy
                    == 1.0
                )
                assert (
                    level.exact_sequence_accuracy
                    == 1.0
                )
                assert (
                    level.structural_accuracy
                    == 1.0
                )
                assert (
                    level.structural_validity
                    == 1.0
                )

    def context_determinism() -> None:

        def it_returns_the_same_metrics_for_the_same_seed() -> None:
            (
                vocabulary,
                x0,
                attention_mask,
                forward_process,
            ) = make_batch()

            model = OracleModel(
                target=x0,
                vocab_size=len(vocabulary),
            )

            config = ReconstructionConfig(
                seed=123
            )

            first = evaluate_reconstruction(
                model=model,
                x0=x0,
                attention_mask=attention_mask,
                vocabulary=vocabulary,
                forward_process=forward_process,
                config=config,
            )

            second = evaluate_reconstruction(
                model=model,
                x0=x0,
                attention_mask=attention_mask,
                vocabulary=vocabulary,
                forward_process=forward_process,
                config=config,
            )

            assert first == second

    def context_invalid_predictions() -> None:

        def it_counts_invalid_structures() -> None:
            (
                vocabulary,
                x0,
                attention_mask,
                forward_process,
            ) = make_batch()

            model = EndModel(
                vocab_size=len(vocabulary),
                end_id=vocabulary.end_id,
            )

            result = evaluate_reconstruction(
                model=model,
                x0=x0,
                attention_mask=attention_mask,
                vocabulary=vocabulary,
                forward_process=forward_process,
                config=ReconstructionConfig(
                    times=(0.8,),
                    seed=42,
                ),
            )

            assert (
                result.levels[0]
                .structural_validity
                < 1.0
            )

    def context_model_mode() -> None:

        def it_restores_training_mode() -> None:
            (
                vocabulary,
                x0,
                attention_mask,
                forward_process,
            ) = make_batch()

            model = OracleModel(
                target=x0,
                vocab_size=len(vocabulary),
            )

            model.train()

            evaluate_reconstruction(
                model=model,
                x0=x0,
                attention_mask=attention_mask,
                vocabulary=vocabulary,
                forward_process=forward_process,
            )

            assert model.training
