from dataclasses import dataclass
from typing import Protocol

from src.encoding.tokens import (
    END_TOKEN,
    PAD_TOKEN,
)


class FlatExpressionLike(Protocol):
    tokens: tuple[str, ...]
    depths: tuple[int, ...]


@dataclass(frozen=True)
class ModelSequence:
    tokens: tuple[str, ...]
    depths: tuple[int, ...]


@dataclass(frozen=True)
class PaddedSequence:
    tokens: tuple[str, ...]
    depths: tuple[int, ...]
    attention_mask: tuple[bool, ...]


class SequenceError(ValueError):
    pass


def add_end(
    expression: FlatExpressionLike,
) -> ModelSequence:
    sequence = ModelSequence(
        tokens=(
            expression.tokens
            + (END_TOKEN,)
        ),
        depths=(
            expression.depths
            + (0,)
        ),
    )

    validate_model_sequence(
        sequence
    )

    return sequence


def validate_model_sequence(
    sequence: ModelSequence,
) -> None:
    if (
        len(sequence.tokens)
        != len(sequence.depths)
    ):
        raise SequenceError(
            "tokens and depths must have the same length"
        )

    if not sequence.tokens:
        raise SequenceError(
            "sequence cannot be empty"
        )

    if any(
        not isinstance(depth, int)
        or depth < 0
        for depth in sequence.depths
    ):
        raise SequenceError(
            "depths must be non-negative integers"
        )

    end_positions = tuple(
        index
        for index, token in enumerate(
            sequence.tokens
        )
        if token == END_TOKEN
    )

    if end_positions != (
        len(sequence.tokens) - 1,
    ):
        raise SequenceError(
            "sequence must contain exactly one trailing END"
        )

    if sequence.depths[-1] != 0:
        raise SequenceError(
            "END must have depth 0"
        )

    if PAD_TOKEN in sequence.tokens:
        raise SequenceError(
            "unpadded sequence cannot contain PAD"
        )


def pad(
    sequence: ModelSequence,
    max_len: int,
) -> PaddedSequence:
    validate_model_sequence(
        sequence
    )

    if max_len <= 0:
        raise SequenceError(
            "max_len must be positive"
        )

    if len(sequence.tokens) > max_len:
        raise SequenceError(
            f"sequence length {len(sequence.tokens)} "
            f"exceeds max_len={max_len}"
        )

    pad_count = (
        max_len
        - len(sequence.tokens)
    )

    padded = PaddedSequence(
        tokens=(
            sequence.tokens
            + (PAD_TOKEN,) * pad_count
        ),
        depths=(
            sequence.depths
            + (0,) * pad_count
        ),
        attention_mask=(
            (True,) * len(sequence.tokens)
            + (False,) * pad_count
        ),
    )

    validate_padded_sequence(
        padded
    )

    return padded


def validate_padded_sequence(
    sequence: PaddedSequence,
) -> None:
    length = len(
        sequence.tokens
    )

    if (
        len(sequence.depths) != length
        or len(sequence.attention_mask) != length
    ):
        raise SequenceError(
            "tokens, depths, and attention mask "
            "must have the same length"
        )

    if any(
        not isinstance(depth, int)
        or depth < 0
        for depth in sequence.depths
    ):
        raise SequenceError(
            "depths must be non-negative integers"
        )

    try:
        end_index = (
            sequence.tokens.index(
                END_TOKEN
            )
        )
    except ValueError as error:
        raise SequenceError(
            "padded sequence must contain END"
        ) from error

    if END_TOKEN in sequence.tokens[
        end_index + 1:
    ]:
        raise SequenceError(
            "padded sequence cannot contain "
            "multiple END tokens"
        )

    for index, token in enumerate(
        sequence.tokens
    ):
        active = (
            index <= end_index
        )

        if (
            sequence.attention_mask[index]
            != active
        ):
            raise SequenceError(
                "attention mask is inconsistent "
                "with END position"
            )

        if (
            active
            and token == PAD_TOKEN
        ):
            raise SequenceError(
                "PAD cannot appear before END"
            )

        if (
            not active
            and token != PAD_TOKEN
        ):
            raise SequenceError(
                "only PAD may appear after END"
            )

        if (
            not active
            and sequence.depths[index] != 0
        ):
            raise SequenceError(
                "PAD must have depth 0"
            )

    if sequence.depths[
        end_index
    ] != 0:
        raise SequenceError(
            "END must have depth 0"
        )


def structural_tokens(
    sequence: ModelSequence,
) -> tuple[str, ...]:
    validate_model_sequence(
        sequence
    )

    return sequence.tokens[:-1]


def structural_depths(
    sequence: ModelSequence,
) -> tuple[int, ...]:
    validate_model_sequence(
        sequence
    )

    return sequence.depths[:-1]
