import torch
from torch import nn

from src.data.records import GoldExample
from src.diffusion.forward import MaskForwardProcess
from src.diffusion.schedule import LinearMaskSchedule
from src.encoding.sequence import ModelSequence
from src.encoding.vocabulary import ModelVocabulary
from src.evaluation.inspection import (
    inspect_reconstruction_examples,
)


class FixedModel(nn.Module):
    def __init__(
        self,
        *,
        target: torch.Tensor,
        vocab_size: int,
    ) -> None:
        super().__init__()

        self.anchor = nn.Parameter(
            torch.zeros(())
        )

        self.register_buffer(
            "target",
            target,
        )

        self.vocab_size = vocab_size

    def forward(
        self,
        x_t,
        t,
        depth_ids: torch.Tensor | None = None,
    ):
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


def describe_inspection() -> None:

    def context_reconstruction_examples() -> None:

        def it_exposes_gold_noise_and_prediction() -> None:
            vocabulary = ModelVocabulary(
                morphemes=(
                    "中",
                    "国",
                )
            )

            example = GoldExample(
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
            )

            encoded = torch.tensor(
                [
                    vocabulary.encode(
                        example.sequence.tokens
                    )
                ],
                dtype=torch.long,
            )

            result = inspect_reconstruction_examples(
                model=FixedModel(
                    target=encoded,
                    vocab_size=len(
                        vocabulary
                    ),
                ),
                examples=(
                    example,
                ),
                vocabulary=vocabulary,
                forward_process=(
                    MaskForwardProcess(
                        schedule=(
                            LinearMaskSchedule()
                        ),
                        mask_id=(
                            vocabulary.mask_id
                        ),
                        pad_id=(
                            vocabulary.pad_id
                        ),
                    )
                ),
                max_len=8,
                time=0.5,
                seed=42,
            )

            assert len(result) == 1
            assert result[0].word == "中国"
            assert result[0].exact
            assert result[0].structural_match
            assert result[0].structurally_valid
