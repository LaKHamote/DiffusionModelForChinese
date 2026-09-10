import pytest

from src.encoding.sequence import (
    ModelSequence,
    PaddedSequence,
    SequenceError,
    add_end,
    pad,
    structural_tokens,
    validate_model_sequence,
    validate_padded_sequence,
)
from src.swwc.serialization import FlatExpression


def describe_model_sequence() -> None:

    def context_end_token() -> None:

        def it_adds_end_with_depth_zero() -> None:
            flat = FlatExpression(
                tokens=(
                    "CO-SYN",
                    "/",
                    "<",
                    "计",
                    ",",
                    "算",
                    ">",
                ),
                depths=(
                    0,
                    0,
                    0,
                    1,
                    0,
                    1,
                    0,
                ),
            )

            sequence = add_end(flat)

            assert sequence.tokens[-1] == "END"
            assert sequence.depths[-1] == 0

        def it_requires_exactly_one_trailing_end() -> None:
            sequence = ModelSequence(
                tokens=(
                    "计",
                    "END",
                    "END",
                ),
                depths=(
                    0,
                    0,
                    0,
                ),
            )

            with pytest.raises(SequenceError):
                validate_model_sequence(sequence)

    def context_padding() -> None:

        def it_pads_after_end_only() -> None:
            sequence = ModelSequence(
                tokens=(
                    "计",
                    "END",
                ),
                depths=(
                    0,
                    0,
                ),
            )

            padded = pad(
                sequence,
                max_len=5,
            )

            assert padded.tokens == (
                "计",
                "END",
                "PAD",
                "PAD",
                "PAD",
            )

            assert padded.attention_mask == (
                True,
                True,
                False,
                False,
                False,
            )

        def it_rejects_structural_truncation() -> None:
            sequence = ModelSequence(
                tokens=(
                    "计",
                    "END",
                ),
                depths=(
                    0,
                    0,
                ),
            )

            with pytest.raises(SequenceError):
                pad(
                    sequence,
                    max_len=1,
                )

        def it_rejects_non_pad_tokens_after_end() -> None:
            padded = PaddedSequence(
                tokens=(
                    "计",
                    "END",
                    "算",
                ),
                depths=(
                    0,
                    0,
                    0,
                ),
                attention_mask=(
                    True,
                    True,
                    False,
                ),
            )

            with pytest.raises(SequenceError):
                validate_padded_sequence(
                    padded
                )

    def context_structural_view() -> None:

        def it_removes_only_the_trailing_end() -> None:
            sequence = ModelSequence(
                tokens=(
                    "计算",
                    "END",
                ),
                depths=(
                    0,
                    0,
                ),
            )

            assert structural_tokens(
                sequence
            ) == (
                "计算",
            )
