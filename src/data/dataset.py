import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from src.data.records import GoldExample
from src.domain import DomainKind
from src.encoding.sequence import (
    ModelSequence,
    SequenceError,
    structural_tokens,
    validate_model_sequence,
)
from src.swwc.parser import (
    parse as parse_swwc,
)
from src.swwc.serialization import (
    flatten as flatten_swwc,
)
from src.swpc.parser import (
    parse as parse_swpc,
)
from src.swpc.serialization import (
    flatten as flatten_swpc,
)


class DatasetError(ValueError):
    pass


def load_gold_dataset(
    path: str | Path,
    *,
    domain: DomainKind | str = DomainKind.SWWC,
    validate_structure: bool = True,
) -> tuple[GoldExample, ...]:
    path = Path(
        path
    )

    try:
        resolved_domain = DomainKind(
            domain
        )
    except (
        TypeError,
        ValueError,
    ) as error:
        raise DatasetError(
            f"unsupported domain {domain!r}"
        ) from error

    examples = []

    with path.open(
        encoding="utf-8",
    ) as file:
        for line_number, line in enumerate(
            file,
            start=1,
        ):
            if not line.strip():
                continue

            try:
                data = json.loads(
                    line
                )

                example = _build_example(
                    data,
                    domain=resolved_domain,
                    validate_structure=(
                        validate_structure
                    ),
                )
            except (
                json.JSONDecodeError,
                KeyError,
                TypeError,
                ValueError,
                SequenceError,
            ) as error:
                raise DatasetError(
                    f"{path}:{line_number}: {error}"
                ) from error

            examples.append(
                example
            )

    return tuple(
        examples
    )


def _build_example(
    data: Mapping[str, Any],
    *,
    domain: DomainKind,
    validate_structure: bool,
) -> GoldExample:
    if not isinstance(
        data,
        Mapping,
    ):
        raise DatasetError(
            "dataset row must be a JSON object"
        )

    word = _read_example_text(
        data,
        domain=domain,
    )

    freq = data[
        "freq"
    ]

    raw_tokens = data[
        "tokens"
    ]

    raw_depths = data[
        "depths"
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
        raise DatasetError(
            "freq must be a finite non-negative number"
        )

    if not isinstance(
        raw_tokens,
        (list, tuple),
    ):
        raise DatasetError(
            "tokens must be a sequence"
        )

    if not all(
        isinstance(token, str)
        and token
        for token in raw_tokens
    ):
        raise DatasetError(
            "tokens must contain non-empty strings"
        )

    if not isinstance(
        raw_depths,
        (list, tuple),
    ):
        raise DatasetError(
            "depths must be a sequence"
        )

    sequence = ModelSequence(
        tokens=tuple(
            raw_tokens
        ),
        depths=tuple(
            raw_depths
        ),
    )

    validate_model_sequence(
        sequence
    )

    if validate_structure:
        _validate_structure(
            word,
            sequence,
            domain=domain,
        )

    return GoldExample(
        word=word,
        freq=float(
            freq
        ),
        sequence=sequence,
    )


def _read_example_text(
    data: Mapping[str, Any],
    *,
    domain: DomainKind,
) -> str:
    field = (
        "word"
        if domain is DomainKind.SWWC
        else "char"
    )

    value = data[
        field
    ]

    if (
        not isinstance(
            value,
            str,
        )
        or not value
    ):
        raise DatasetError(
            f"{field} must be a non-empty string"
        )

    return value


def _validate_structure(
    word: str,
    sequence: ModelSequence,
    *,
    domain: DomainKind,
) -> None:
    tokens = structural_tokens(
        sequence
    )

    if domain is DomainKind.SWWC:
        expression = parse_swwc(
            tokens
        )

        serialized = flatten_swwc(
            expression
        )
    else:
        expression = parse_swpc(
            tokens
        )

        serialized = flatten_swpc(
            expression
        )

    expected_tokens = (
        sequence.tokens[:-1]
    )

    expected_depths = (
        sequence.depths[:-1]
    )

    if (
        serialized.tokens
        != expected_tokens
    ):
        raise DatasetError(
            f"token round-trip mismatch "
            f"for {word!r}"
        )

    if (
        serialized.depths
        != expected_depths
    ):
        raise DatasetError(
            f"depth round-trip mismatch "
            f"for {word!r}"
        )
