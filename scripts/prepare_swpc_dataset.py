import argparse
import json
from pathlib import Path
from typing import Any

from src.swpc.dataset import (
    CorpusRecord,
    SPLIT_NAMES,
    deduplicate_exact,
    split_by_character,
)
from src.swpc.validation import (
    RecordValidationError,
    ValidatedRecord,
    validate_record,
)


def prepare_dataset(
    input_dir: Path,
    output_dir: Path,
    *,
    seed: int,
    train_ratio: float,
    valid_ratio: float,
) -> dict[str, Any]:
    if input_dir.resolve() == output_dir.resolve():
        raise ValueError(
            "output directory must differ "
            "from input directory"
        )

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    accepted = []
    rejected = []

    input_count = 0

    for source_split in SPLIT_NAMES:
        path = (
            input_dir
            / f"{source_split}.jsonl"
        )

        with path.open(
            encoding="utf-8",
        ) as stream:
            for line_number, line in enumerate(
                stream,
                start=1,
            ):
                if not line.strip():
                    continue

                input_count += 1

                record = json.loads(
                    line
                )

                try:
                    validated = validate_record(
                        record
                    )
                except (
                    RecordValidationError,
                    KeyError,
                    TypeError,
                ) as error:
                    rejected.append(
                        {
                            "source_split": source_split,
                            "source_line": line_number,
                            "error": str(error),
                            "record": record,
                        }
                    )
                    continue

                accepted.append(
                    CorpusRecord(
                        source_split=source_split,
                        source_line=line_number,
                        record=validated,
                    )
                )

    clean_records, duplicates = (
        deduplicate_exact(
            accepted
        )
    )

    splits = split_by_character(
        clean_records,
        seed=seed,
        train_ratio=train_ratio,
        valid_ratio=valid_ratio,
    )

    _write_rejects(
        output_dir
        / "rejects.jsonl",
        rejected,
    )

    _write_duplicates(
        output_dir
        / "duplicates.jsonl",
        duplicates,
    )

    split_reports = {}

    for split in SPLIT_NAMES:
        path = (
            output_dir
            / f"{split}.jsonl"
        )

        records = splits[
            split
        ]

        _write_records(
            path,
            records,
        )

        split_reports[
            split
        ] = _split_report(
            records
        )

    report = {
        "seed": seed,
        "ratios": {
            "train": train_ratio,
            "valid": valid_ratio,
            "test": (
                1.0
                - train_ratio
                - valid_ratio
            ),
        },
        "input_records": input_count,
        "accepted_before_dedup": len(
            accepted
        ),
        "rejected_records": len(
            rejected
        ),
        "exact_duplicates_removed": len(
            duplicates
        ),
        "clean_records": len(
            clean_records
        ),
        "unique_characters": len(
            {
                item.record.char
                for item in clean_records
            }
        ),
        "splits": split_reports,
    }

    with (
        output_dir
        / "report.json"
    ).open(
        "w",
        encoding="utf-8",
    ) as stream:
        json.dump(
            report,
            stream,
            ensure_ascii=False,
            indent=2,
        )

        stream.write(
            "\n"
        )

    return report


def _record_dict(
    record: ValidatedRecord,
) -> dict[str, Any]:
    return {
        "hanzi_id": record.hanzi_id,
        "char": record.char,
        "freq": record.freq,
        "tokens": list(
            record.tokens
        ),
        "depths": list(
            record.depths
        ),
    }


def _write_records(
    path: Path,
    records: tuple[
        CorpusRecord,
        ...,
    ],
) -> None:
    with path.open(
        "w",
        encoding="utf-8",
    ) as stream:
        for item in records:
            stream.write(
                json.dumps(
                    _record_dict(
                        item.record
                    ),
                    ensure_ascii=False,
                )
            )

            stream.write(
                "\n"
            )


def _write_rejects(
    path: Path,
    rejects: list[
        dict[str, Any]
    ],
) -> None:
    with path.open(
        "w",
        encoding="utf-8",
    ) as stream:
        for reject in rejects:
            stream.write(
                json.dumps(
                    reject,
                    ensure_ascii=False,
                )
            )

            stream.write(
                "\n"
            )


def _write_duplicates(
    path: Path,
    duplicates,
) -> None:
    with path.open(
        "w",
        encoding="utf-8",
    ) as stream:
        for duplicate in duplicates:
            payload = {
                "char": (
                    duplicate.kept.record.char
                ),
                "tokens": list(
                    duplicate.kept.record.tokens
                ),
                "kept": {
                    "source_split": (
                        duplicate.kept.source_split
                    ),
                    "source_line": (
                        duplicate.kept.source_line
                    ),
                    "record": _record_dict(
                        duplicate.kept.record
                    ),
                },
                "discarded": {
                    "source_split": (
                        duplicate.discarded.source_split
                    ),
                    "source_line": (
                        duplicate.discarded.source_line
                    ),
                    "record": _record_dict(
                        duplicate.discarded.record
                    ),
                },
            }

            stream.write(
                json.dumps(
                    payload,
                    ensure_ascii=False,
                )
            )

            stream.write(
                "\n"
            )


def _split_report(
    records: tuple[
        CorpusRecord,
        ...,
    ],
) -> dict[str, int]:
    if not records:
        return {
            "records": 0,
            "unique_characters": 0,
            "max_token_length": 0,
            "max_structural_depth": 0,
        }

    return {
        "records": len(
            records
        ),
        "unique_characters": len(
            {
                item.record.char
                for item in records
            }
        ),
        "max_token_length": max(
            len(
                item.record.tokens
            )
            for item in records
        ),
        "max_structural_depth": max(
            max(
                item.record.depths
            )
            for item in records
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Validate, deduplicate, and rebuild "
            "leakage-free SWPC train/valid/test splits."
        )
    )

    parser.add_argument(
        "input_dir",
        type=Path,
        help=(
            "Directory containing the original "
            "train.jsonl, valid.jsonl, and test.jsonl."
        ),
    )

    parser.add_argument(
        "output_dir",
        type=Path,
        help=(
            "Destination directory for cleaned splits, "
            "rejects, duplicates, and report."
        ),
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
    )

    parser.add_argument(
        "--valid-ratio",
        type=float,
        default=0.1,
    )

    args = parser.parse_args()

    report = prepare_dataset(
        args.input_dir,
        args.output_dir,
        seed=args.seed,
        train_ratio=args.train_ratio,
        valid_ratio=args.valid_ratio,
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
