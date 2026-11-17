import math
import random
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass

from src.swpc.validation import ValidatedRecord


SPLIT_NAMES = (
    "train",
    "valid",
    "test",
)

_SOURCE_SPLIT_RANK = {
    split: index
    for index, split in enumerate(SPLIT_NAMES)
}


class DatasetError(ValueError):
    pass


@dataclass(frozen=True)
class CorpusRecord:
    source_split: str
    source_line: int
    record: ValidatedRecord


@dataclass(frozen=True)
class DuplicateRecord:
    kept: CorpusRecord
    discarded: CorpusRecord


def exact_record_key(
    item: CorpusRecord,
) -> tuple[str, tuple[str, ...]]:
    return (
        item.record.char,
        item.record.tokens,
    )


def deduplicate_exact(
    records: Sequence[CorpusRecord],
) -> tuple[
    tuple[CorpusRecord, ...],
    tuple[DuplicateRecord, ...],
]:
    ordered = sorted(
        records,
        key=_canonical_source_key,
    )

    seen = {}
    kept = []
    duplicates = []

    for item in ordered:
        key = exact_record_key(
            item
        )

        previous = seen.get(
            key
        )

        if previous is not None:
            duplicates.append(
                DuplicateRecord(
                    kept=previous,
                    discarded=item,
                )
            )
            continue

        seen[key] = item
        kept.append(
            item
        )

    kept.sort(
        key=_stable_record_key
    )

    return (
        tuple(kept),
        tuple(duplicates),
    )


def split_by_character(
    records: Sequence[CorpusRecord],
    *,
    seed: int,
    train_ratio: float = 0.8,
    valid_ratio: float = 0.1,
) -> dict[str, tuple[CorpusRecord, ...]]:
    test_ratio = (
        1.0
        - train_ratio
        - valid_ratio
    )

    ratios = (
        train_ratio,
        valid_ratio,
        test_ratio,
    )

    _validate_ratios(
        ratios
    )

    groups = defaultdict(
        list
    )

    for item in records:
        groups[
            item.record.char
        ].append(
            item
        )

    characters = sorted(
        groups
    )

    rng = random.Random(
        seed
    )

    rng.shuffle(
        characters
    )

    counts = _partition_counts(
        len(characters),
        ratios,
    )

    train_count, valid_count, _ = (
        counts
    )

    character_splits = {
        "train": characters[
            :train_count
        ],
        "valid": characters[
            train_count:
            train_count + valid_count
        ],
        "test": characters[
            train_count + valid_count:
        ],
    }

    result = {}

    for split in SPLIT_NAMES:
        split_records = []

        for char in character_splits[
            split
        ]:
            split_records.extend(
                groups[
                    char
                ]
            )

        split_records.sort(
            key=_stable_record_key
        )

        result[
            split
        ] = tuple(
            split_records
        )

    _validate_character_disjointness(
        result
    )

    if sum(
        len(items)
        for items in result.values()
    ) != len(records):
        raise DatasetError(
            "grouped split lost or duplicated records"
        )

    return result


def _canonical_source_key(
    item: CorpusRecord,
) -> tuple[int, int, int]:
    return (
        item.record.hanzi_id,
        _SOURCE_SPLIT_RANK.get(
            item.source_split,
            len(_SOURCE_SPLIT_RANK),
        ),
        item.source_line,
    )


def _stable_record_key(
    item: CorpusRecord,
) -> tuple[
    str,
    tuple[str, ...],
    int,
]:
    return (
        item.record.char,
        item.record.tokens,
        item.record.hanzi_id,
    )


def _validate_ratios(
    ratios: tuple[
        float,
        float,
        float,
    ],
) -> None:
    if any(
        not math.isfinite(ratio)
        or ratio <= 0
        for ratio in ratios
    ):
        raise DatasetError(
            "train, valid, and test ratios "
            "must all be positive"
        )

    if not math.isclose(
        sum(ratios),
        1.0,
        rel_tol=0.0,
        abs_tol=1e-12,
    ):
        raise DatasetError(
            "split ratios must sum to 1"
        )


def _partition_counts(
    total: int,
    ratios: tuple[
        float,
        float,
        float,
    ],
) -> tuple[int, int, int]:
    raw = [
        total * ratio
        for ratio in ratios
    ]

    counts = [
        math.floor(value)
        for value in raw
    ]

    remainder = (
        total
        - sum(counts)
    )

    order = sorted(
        range(
            len(ratios)
        ),
        key=lambda index: (
            -(raw[index] - counts[index]),
            index,
        ),
    )

    for index in order[
        :remainder
    ]:
        counts[index] += 1

    return tuple(
        counts
    )


def _validate_character_disjointness(
    splits: dict[
        str,
        tuple[CorpusRecord, ...],
    ],
) -> None:
    character_sets = {
        split: {
            item.record.char
            for item in records
        }
        for split, records in splits.items()
    }

    for left_index, left in enumerate(
        SPLIT_NAMES
    ):
        for right in SPLIT_NAMES[
            left_index + 1:
        ]:
            overlap = (
                character_sets[left]
                & character_sets[right]
            )

            if overlap:
                raise DatasetError(
                    "character leakage between "
                    f"{left} and {right}: "
                    f"{sorted(overlap)!r}"
                )
