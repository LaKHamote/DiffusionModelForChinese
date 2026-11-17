import pytest

from src.swpc.dataset import (
    CorpusRecord,
    DatasetError,
    deduplicate_exact,
    split_by_character,
)
from src.swpc.validation import ValidatedRecord
from src.swpc.parser import parse


def _record(
    *,
    hanzi_id: int,
    char: str,
    tokens: tuple[str, ...],
) -> CorpusRecord:
    structural_tokens = (
        tokens[:-1]
    )

    expression = parse(
        structural_tokens
    )

    depths = (
        (0,) * len(tokens)
    )

    return CorpusRecord(
        source_split="train",
        source_line=hanzi_id,
        record=ValidatedRecord(
            hanzi_id=hanzi_id,
            char=char,
            freq=0.0,
            tokens=tokens,
            depths=depths,
            expression=expression,
        ),
    )


def describe_swpc_dataset() -> None:

    def context_exact_deduplication() -> None:

        def it_removes_the_same_character_and_expression() -> None:
            first = _record(
                hanzi_id=1,
                char="世",
                tokens=(
                    "An",
                    "END",
                ),
            )

            duplicate = _record(
                hanzi_id=2,
                char="世",
                tokens=(
                    "An",
                    "END",
                ),
            )

            kept, duplicates = (
                deduplicate_exact(
                    (
                        duplicate,
                        first,
                    )
                )
            )

            assert kept == (
                first,
            )

            assert len(
                duplicates
            ) == 1

            assert (
                duplicates[0].kept
                == first
            )

            assert (
                duplicates[0].discarded
                == duplicate
            )

        def it_preserves_alternative_structures_for_the_same_character() -> None:
            first = _record(
                hanzi_id=1,
                char="世",
                tokens=(
                    "An",
                    "END",
                ),
            )

            second = _record(
                hanzi_id=2,
                char="世",
                tokens=(
                    "Zx",
                    "END",
                ),
            )

            kept, duplicates = (
                deduplicate_exact(
                    (
                        first,
                        second,
                    )
                )
            )

            assert len(
                kept
            ) == 2

            assert duplicates == ()

    def context_grouped_split() -> None:

        def it_keeps_all_representations_of_a_character_together() -> None:
            records = [
                _record(
                    hanzi_id=1,
                    char="世",
                    tokens=(
                        "An",
                        "END",
                    ),
                ),
                _record(
                    hanzi_id=2,
                    char="世",
                    tokens=(
                        "Zx",
                        "END",
                    ),
                ),
            ]

            for index in range(
                3,
                13,
            ):
                records.append(
                    _record(
                        hanzi_id=index,
                        char=f"字{index}",
                        tokens=(
                            "Aa",
                            "END",
                        ),
                    )
                )

            splits = split_by_character(
                records,
                seed=42,
            )

            locations = {
                split
                for split, items
                in splits.items()
                if any(
                    item.record.char
                    == "世"
                    for item in items
                )
            }

            assert len(
                locations
            ) == 1

        def it_has_no_character_leakage() -> None:
            records = tuple(
                _record(
                    hanzi_id=index,
                    char=f"字{index}",
                    tokens=(
                        "Aa",
                        "END",
                    ),
                )
                for index in range(
                    20
                )
            )

            splits = split_by_character(
                records,
                seed=42,
            )

            character_sets = {
                split: {
                    item.record.char
                    for item in items
                }
                for split, items
                in splits.items()
            }

            assert not (
                character_sets["train"]
                & character_sets["valid"]
            )

            assert not (
                character_sets["train"]
                & character_sets["test"]
            )

            assert not (
                character_sets["valid"]
                & character_sets["test"]
            )

        def it_is_deterministic_for_the_same_seed() -> None:
            records = tuple(
                _record(
                    hanzi_id=index,
                    char=f"字{index}",
                    tokens=(
                        "Aa",
                        "END",
                    ),
                )
                for index in range(
                    30
                )
            )

            first = split_by_character(
                records,
                seed=123,
            )

            second = split_by_character(
                records,
                seed=123,
            )

            assert first == second

        def it_allocates_characters_using_80_10_10() -> None:
            records = tuple(
                _record(
                    hanzi_id=index,
                    char=f"字{index}",
                    tokens=(
                        "Aa",
                        "END",
                    ),
                )
                for index in range(
                    10
                )
            )

            splits = split_by_character(
                records,
                seed=42,
            )

            assert len(
                splits["train"]
            ) == 8

            assert len(
                splits["valid"]
            ) == 1

            assert len(
                splits["test"]
            ) == 1

    def context_invalid_ratios() -> None:

        def it_rejects_ratios_without_a_positive_test_partition() -> None:
            records = (
                _record(
                    hanzi_id=1,
                    char="字",
                    tokens=(
                        "Aa",
                        "END",
                    ),
                ),
            )

            with pytest.raises(
                DatasetError
            ):
                split_by_character(
                    records,
                    seed=42,
                    train_ratio=0.9,
                    valid_ratio=0.1,
                )
