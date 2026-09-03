from types import SimpleNamespace

import torch
from torch import nn

from src.encoding.vocabulary import ModelVocabulary
from src.inference.complete import (
    CompletionError,
    complete_sequence,
)


class FixedModel(nn.Module):
    def __init__(
        self,
        *,
        vocabulary: ModelVocabulary,
        preferred_token: str,
    ) -> None:
        super().__init__()

        self.anchor = nn.Parameter(
            torch.zeros(())
        )

        self.config = SimpleNamespace(
            vocab_size=len(
                vocabulary
            ),
            max_len=30,
        )

        self.preferred_id = (
            vocabulary.encode(
                (
                    preferred_token,
                )
            )[0]
        )

    def forward(
        self,
        x_t,
        t,
    ):
        scores = torch.full(
            (
                *x_t.shape,
                self.config.vocab_size,
            ),
            -20.0,
            device=x_t.device,
        )

        scores[
            ...,
            self.preferred_id
        ] = 20.0

        return scores


def describe_complete_sequence() -> None:

    def context_partial_structure() -> None:

        def it_fills_mask_and_reports_structure() -> None:
            vocabulary = ModelVocabulary(
                morphemes=(
                    "很",
                    "多",
                )
            )

            model = FixedModel(
                vocabulary=vocabulary,
                preferred_token="MH",
            )

            result = complete_sequence(
                model=model,
                tokens=(
                    "MASK",
                    "/",
                    "<",
                    "很",
                    ",",
                    "多",
                    ">",
                    "END",
                ),
                vocabulary=vocabulary,
                top_k=3,
            )

            assert result.time == 0.125

            assert (
                result.predicted_tokens
                == (
                    "MH",
                    "/",
                    "<",
                    "很",
                    ",",
                    "多",
                    ">",
                    "END",
                )
            )

            assert result.supported_valid
            assert result.canonical_valid

            assert (
                result.predictions[
                    0
                ].position
                == 0
            )

            assert (
                result.predictions[
                    0
                ].candidates[
                    0
                ].token
                == "MH"
            )

    def context_all_mask() -> None:

        def it_requires_generate_instead() -> None:
            vocabulary = ModelVocabulary(
                morphemes=(
                    "很",
                )
            )

            model = FixedModel(
                vocabulary=vocabulary,
                preferred_token="很",
            )

            try:
                complete_sequence(
                    model=model,
                    tokens=(
                        "MASK",
                        "MASK",
                    ),
                    vocabulary=vocabulary,
                )
            except CompletionError:
                pass
            else:
                raise AssertionError(
                    "expected CompletionError"
                )
