import argparse
import json
import math
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

from src.adapters.swwc_tree import RawTreeError, from_dict
from src.encoding.sequence import add_end
from src.swwc.serialization import flatten
from src.swwc.symbols import DIRECTION_MARKERS


class ExportError(ValueError):
    pass


def export_dataset(
    input_path: Path,
    output_path: Path,
    *,
    default_direction: str | None,
    compatibility_mode: bool,
) -> dict:
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    count = 0
    max_length = 0
    max_depth = 0

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as output:
        for line_number, raw_record in _read_jsonl(input_path):
            try:
                record = _build_processed_record(
                    raw_record,
                    default_direction=default_direction,
                    compatibility_mode=compatibility_mode,
                )
            except (
                ExportError,
                RawTreeError,
                KeyError,
                TypeError,
                ValueError,
            ) as error:
                raise ExportError(
                    f"{input_path}:{line_number}: {error}"
                ) from error

            output.write(
                json.dumps(
                    record,
                    ensure_ascii=False,
                )
            )
            output.write("\n")

            count += 1
            max_length = max(
                max_length,
                len(record["tokens"]),
            )
            max_depth = max(
                max_depth,
                max(record["depths"]),
            )

    return {
        "examples": count,
        "max_token_length": max_length,
        "max_structural_depth": max_depth,
        "compatibility_mode": compatibility_mode,
        "default_direction": default_direction,
    }


def _read_jsonl(
    path: Path,
) -> Iterator[tuple[int, Mapping[str, Any]]]:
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
                record = json.loads(line)
            except json.JSONDecodeError as error:
                raise ExportError(
                    f"{path}:{line_number}: invalid JSON"
                ) from error

            if not isinstance(record, Mapping):
                raise ExportError(
                    f"{path}:{line_number}: "
                    "record must be a JSON object"
                )

            yield line_number, record


def _build_processed_record(
    record: Mapping[str, Any],
    *,
    default_direction: str | None,
    compatibility_mode: bool,
) -> dict:
    word = record["word_text"]
    freq = record["freq"]
    raw_tree = record["swwc_expression"]

    if not isinstance(word, str) or not word:
        raise ExportError(
            "word_text must be a non-empty string"
        )

    if (
        isinstance(freq, bool)
        or not isinstance(freq, (int, float))
        or not math.isfinite(freq)
        or freq < 0
    ):
        raise ExportError(
            "freq must be a finite non-negative number"
        )

    if not isinstance(raw_tree, Mapping):
        raise ExportError(
            "swwc_expression must be a JSON object"
        )

    expression = from_dict(
        raw_tree,
        default_direction=default_direction,
        compatibility_mode=compatibility_mode,
    )

    flat = flatten(expression)
    sequence = add_end(flat)

    return {
        "word": word,
        "freq": float(freq),
        "tokens": list(sequence.tokens),
        "depths": list(sequence.depths),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Convert raw SWWC database records into "
            "validated model-facing JSONL."
        )
    )

    parser.add_argument(
        "input",
        type=Path,
        help="Raw JSONL exported from the SWWC database.",
    )

    parser.add_argument(
        "output",
        type=Path,
        help="Destination processed JSONL.",
    )

    parser.add_argument(
        "--default-direction",
        choices=DIRECTION_MARKERS,
        default=None,
        help=(
            "Direction used only when a raw structural "
            "node has no delim value."
        ),
    )

    parser.add_argument(
        "--compatibility-mode",
        action="store_true",
        help=(
            "Enable documented legacy normalization, "
            "including CO--SYN and degenerate MH/PRE wrappers."
        ),
    )

    args = parser.parse_args()

    report = export_dataset(
        args.input,
        args.output,
        default_direction=args.default_direction,
        compatibility_mode=args.compatibility_mode,
    )

    print(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
