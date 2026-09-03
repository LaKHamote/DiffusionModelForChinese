import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from src.data.records import GoldExample
from src.encoding.sequence import (
    ModelSequence,
    SequenceError,
    structural_tokens,
    validate_model_sequence,
)
from src.swwc.parser import ParseError, parse
from src.swwc.serialization import flatten


class DatasetError(ValueError):
    pass


def load_gold_dataset(
    path: str | Path,
    *,
    validate_structure: bool = True,
) -> tuple[GoldExample, ...]:
    path = Path(path)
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
                data = json.loads(line)
                example = _build_example(
                    data,
                    validate_structure=validate_structure,
                )
            except (
                json.JSONDecodeError,
                KeyError,
                TypeError,
                ValueError,
                ParseError,
                SequenceError,
            ) as error:
                raise DatasetError(
                    f"{path}:{line_number}: {error}"
                ) from error

            examples.append(example)

    return tuple(examples)


def _build_example(
    data: Mapping[str, Any],
    *,
    validate_structure: bool,
) -> GoldExample:
    if not isinstance(data, Mapping):
        raise DatasetError(
            "dataset row must be a JSON object"
        )

    word = data["word"]
    freq = data["freq"]
    raw_tokens = data["tokens"]
    raw_depths = data["depths"]

    if not isinstance(word, str) or not word:
        raise DatasetError(
            "word must be a non-empty string"
        )

    if (
        isinstance(freq, bool)
        or not isinstance(freq, (int, float))
        or not math.isfinite(freq)
        or freq < 0
    ):
        raise DatasetError(
            "freq must be a finite non-negative number"
        )

    if not isinstance(raw_tokens, (list, tuple)):
        raise DatasetError(
            "tokens must be a sequence"
        )

    if not all(
        isinstance(token, str) and token
        for token in raw_tokens
    ):
        raise DatasetError(
            "tokens must contain non-empty strings"
        )

    if not isinstance(raw_depths, (list, tuple)):
        raise DatasetError(
            "depths must be a sequence"
        )

    sequence = ModelSequence(
        tokens=tuple(raw_tokens),
        depths=tuple(raw_depths),
    )

    validate_model_sequence(sequence)

    if validate_structure:
        _validate_structure(
            word,
            sequence,
        )

    return GoldExample(
        word=word,
        freq=float(freq),
        sequence=sequence,
    )


def _validate_structure(
    word: str,
    sequence: ModelSequence,
) -> None:
    expression = parse(
        structural_tokens(sequence)
    )

    serialized = flatten(expression)

    expected_tokens = sequence.tokens[:-1]
    expected_depths = sequence.depths[:-1]

    if serialized.tokens != expected_tokens:
        raise DatasetError(
            f"token round-trip mismatch for {word!r}"
        )

    if serialized.depths != expected_depths:
        raise DatasetError(
            f"depth round-trip mismatch for {word!r}"
        )
