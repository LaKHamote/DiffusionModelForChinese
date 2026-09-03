import random
from dataclasses import dataclass
from typing import Generic, Sequence, TypeVar


T = TypeVar("T")


@dataclass(frozen=True)
class SplitResult(Generic[T]):
    train: tuple[T, ...]
    valid: tuple[T, ...]
    test: tuple[T, ...]
    unused: tuple[T, ...]


class SplitError(ValueError):
    pass


def random_split(
    items: Sequence[T],
    *,
    n_train: int,
    n_valid: int,
    n_test: int,
    seed: int,
) -> SplitResult[T]:
    sizes = (
        n_train,
        n_valid,
        n_test,
    )

    if any(size < 0 for size in sizes):
        raise SplitError(
            "split sizes cannot be negative"
        )

    requested = sum(sizes)

    if requested > len(items):
        raise SplitError(
            f"requested {requested} examples, "
            f"but only {len(items)} are available"
        )

    shuffled = list(items)
    random.Random(seed).shuffle(shuffled)

    train_end = n_train
    valid_end = train_end + n_valid
    test_end = valid_end + n_test

    return SplitResult(
        train=tuple(
            shuffled[:train_end]
        ),
        valid=tuple(
            shuffled[train_end:valid_end]
        ),
        test=tuple(
            shuffled[valid_end:test_end]
        ),
        unused=tuple(
            shuffled[test_end:]
        ),
    )
