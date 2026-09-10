import pytest

from src.data.split import (
    SplitError,
    random_split,
)


def describe_random_split() -> None:

    def context_valid_split() -> None:

        def it_is_deterministic_for_the_same_seed() -> None:
            items = tuple(range(10))

            first = random_split(
                items,
                n_train=6,
                n_valid=2,
                n_test=2,
                seed=42,
            )

            second = random_split(
                items,
                n_train=6,
                n_valid=2,
                n_test=2,
                seed=42,
            )

            assert first == second

        def it_preserves_every_requested_item_once() -> None:
            items = tuple(range(10))

            split = random_split(
                items,
                n_train=6,
                n_valid=2,
                n_test=1,
                seed=42,
            )

            combined = (
                split.train
                + split.valid
                + split.test
                + split.unused
            )

            assert sorted(combined) == list(items)

    def context_invalid_split() -> None:

        def it_rejects_more_items_than_available() -> None:
            with pytest.raises(SplitError):
                random_split(
                    (1, 2),
                    n_train=2,
                    n_valid=1,
                    n_test=0,
                    seed=42,
                )
