import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from src.encoding.tokens import END_TOKEN
from src.swpc.expression import Expression
from src.swpc.parser import ParseError, parse
from src.swpc.serialization import flatten


class RecordValidationError(ValueError):
    pass


@dataclass(frozen=True)
class ValidatedRecord:
    hanzi_id: int
    char: str
    freq: float
    tokens: tuple[str, ...]
    depths: tuple[int, ...]
    expression: Expression


def validate_record(
    record: Mapping[str, Any],
) -> ValidatedRecord:
    hanzi_id = _read_hanzi_id(
        record
    )

    char = _read_char(
        record
    )

    freq = _read_freq(
        record
    )

    tokens = _read_tokens(
        record
    )

    depths = _read_depths(
        record
    )

    if len(tokens) != len(depths):
        raise RecordValidationError(
            "tokens and depths must have the same length: "
            f"tokens={len(tokens)}, depths={len(depths)}"
        )

    if not tokens:
        raise RecordValidationError(
            "token sequence must not be empty"
        )

    if tokens[-1] != END_TOKEN:
        raise RecordValidationError(
            f"token sequence must end with {END_TOKEN!r}"
        )

    if tokens.count(END_TOKEN) != 1:
        raise RecordValidationError(
            f"token sequence must contain exactly one {END_TOKEN!r}"
        )

    if depths[-1] != 0:
        raise RecordValidationError(
            f"{END_TOKEN} must have depth 0, got {depths[-1]}"
        )

    structural_tokens = tokens[:-1]
    structural_depths = depths[:-1]

    if not structural_tokens:
        raise RecordValidationError(
            "structural sequence before END must not be empty"
        )

    try:
        expression = parse(
            structural_tokens
        )
    except ParseError as error:
        raise RecordValidationError(
            str(error)
        ) from error

    flat = flatten(
        expression
    )

    if flat.tokens != structural_tokens:
        raise RecordValidationError(
            "structural token round-trip mismatch: "
            f"source={structural_tokens!r}, "
            f"serialized={flat.tokens!r}"
        )

    if flat.depths != structural_depths:
        raise RecordValidationError(
            "structural depth round-trip mismatch: "
            f"source={structural_depths!r}, "
            f"serialized={flat.depths!r}"
        )

    return ValidatedRecord(
        hanzi_id=hanzi_id,
        char=char,
        freq=freq,
        tokens=tokens,
        depths=depths,
        expression=expression,
    )


def is_valid_record(
    record: Mapping[str, Any],
) -> bool:
    try:
        validate_record(
            record
        )
    except (
        RecordValidationError,
        KeyError,
        TypeError,
    ):
        return False

    return True


def _read_hanzi_id(
    record: Mapping[str, Any],
) -> int:
    hanzi_id = record[
        "hanzi_id"
    ]

    if (
        isinstance(hanzi_id, bool)
        or not isinstance(
            hanzi_id,
            int,
        )
    ):
        raise RecordValidationError(
            "hanzi_id must be an integer"
        )

    return hanzi_id


def _read_char(
    record: Mapping[str, Any],
) -> str:
    char = record[
        "char"
    ]

    if (
        not isinstance(
            char,
            str,
        )
        or not char
    ):
        raise RecordValidationError(
            "char must be a non-empty string"
        )

    return char


def _read_freq(
    record: Mapping[str, Any],
) -> float:
    freq = record[
        "freq"
    ]

    if (
        isinstance(freq, bool)
        or not isinstance(
            freq,
            (int, float),
        )
        or not math.isfinite(
            freq
        )
        or freq < 0
    ):
        raise RecordValidationError(
            "freq must be a finite non-negative number"
        )

    return float(
        freq
    )


def _read_tokens(
    record: Mapping[str, Any],
) -> tuple[str, ...]:
    tokens = record[
        "tokens"
    ]

    if not isinstance(
        tokens,
        (list, tuple),
    ):
        raise RecordValidationError(
            "tokens must be a sequence"
        )

    result = tuple(
        tokens
    )

    if any(
        not isinstance(token, str)
        for token in result
    ):
        raise RecordValidationError(
            "tokens must contain only strings"
        )

    return result


def _read_depths(
    record: Mapping[str, Any],
) -> tuple[int, ...]:
    depths = record[
        "depths"
    ]

    if not isinstance(
        depths,
        (list, tuple),
    ):
        raise RecordValidationError(
            "depths must be a sequence"
        )

    result = tuple(
        depths
    )

    for depth in result:
        if (
            isinstance(depth, bool)
            or not isinstance(
                depth,
                int,
            )
            or depth < 0
        ):
            raise RecordValidationError(
                "depths must contain only non-negative integers"
            )

    return result
