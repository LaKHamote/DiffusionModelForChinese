from types import SimpleNamespace

import torch
from torch import nn

from src.diffusion.schedule import LinearMaskSchedule
from src.diffusion.sampler import MaskReverseSampler
from src.encoding.candidates import clean_candidate_ids
from src.encoding.vocabulary import ModelVocabulary
from src.inference.infill import (
    InfillError,
    infill_sequence,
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
            vocab_size=len(vocabulary),
            max_len=30,
        )

        self.preferred_id = (
            vocabulary.encode(
                (preferred_token,)
            )[0]
        )

    def forward(self, x_t, t):
        scores = torch.full(
            (*x_t.shape, self.config.vocab_size),
            -20.0,
            device=x_t.device,
        )

        scores[..., self.preferred_id] = 20.0

        return scores


def _make_sampler(
    vocabulary: ModelVocabulary,
) -> MaskReverseSampler:
    return MaskReverseSampler(
        schedule=LinearMaskSchedule(),
        vocab_size=len(vocabulary),
        candidate_ids=clean_candidate_ids(
            vocabulary
        ),
        mask_id=vocabulary.mask_id,
        pad_id=vocabulary.pad_id,
    )


def describe_infill_sequence() -> None:

    def context_partial_structure() -> None:

        def it_fills_mask_and_keeps_known_tokens() -> None:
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

            result = infill_sequence(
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
                sampler=_make_sampler(vocabulary),
                steps=5,
            )

            assert result.mask_count == 1
            assert len(result.samples) == 1

            sample = result.samples[0]

            assert sample.tokens == (
                "MH",
                "/",
                "<",
                "很",
                ",",
                "多",
                ">",
                "END",
            )

            assert sample.supported_valid
            assert sample.canonical_valid

        def it_draws_multiple_samples() -> None:
            vocabulary = ModelVocabulary(
                morphemes=("很",)
            )

            model = FixedModel(
                vocabulary=vocabulary,
                preferred_token="很",
            )

            result = infill_sequence(
                model=model,
                tokens=(
                    "MASK",
                    "MASK",
                    "END",
                ),
                vocabulary=vocabulary,
                sampler=_make_sampler(vocabulary),
                steps=5,
                samples=3,
            )

            assert len(result.samples) == 3

            for sample in result.samples:
                assert sample.tokens == (
                    "很",
                    "很",
                    "END",
                )

    def context_all_mask() -> None:

        def it_requires_generate_instead() -> None:
            vocabulary = ModelVocabulary(
                morphemes=("很",)
            )

            model = FixedModel(
                vocabulary=vocabulary,
                preferred_token="很",
            )

            try:
                infill_sequence(
                    model=model,
                    tokens=(
                        "MASK",
                        "MASK",
                    ),
                    vocabulary=vocabulary,
                    sampler=_make_sampler(vocabulary),
                    steps=5,
                )
            except InfillError:
                pass
            else:
                raise AssertionError(
                    "expected InfillError"
                )

    def context_no_mask() -> None:

        def it_rejects_a_fully_known_sequence() -> None:
            vocabulary = ModelVocabulary(
                morphemes=("很",)
            )

            model = FixedModel(
                vocabulary=vocabulary,
                preferred_token="很",
            )

            try:
                infill_sequence(
                    model=model,
                    tokens=(
                        "很",
                        "END",
                    ),
                    vocabulary=vocabulary,
                    sampler=_make_sampler(vocabulary),
                    steps=5,
                )
            except InfillError:
                pass
            else:
                raise AssertionError(
                    "expected InfillError"
                )
