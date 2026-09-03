from collections import Counter
from collections.abc import Iterable

from src.data.records import GoldExample
from src.encoding.tokens import MODEL_SPECIAL_TOKENS
from src.swwc.symbols import SWWC_RESERVED_SYMBOLS


RESERVED_TOKENS = frozenset(
    MODEL_SPECIAL_TOKENS
    + SWWC_RESERVED_SYMBOLS
)


class MorphemeInventoryError(ValueError):
    pass


def build_morpheme_inventory(
    examples: Iterable[GoldExample],
    *,
    max_size: int | None = None,
) -> tuple[str, ...]:
    if max_size is not None and max_size <= 0:
        raise MorphemeInventoryError(
            "max_size must be positive"
        )

    counts = Counter()

    for example in examples:
        for token in example.sequence.tokens:
            if token not in RESERVED_TOKENS:
                counts[token] += 1

    ordered = sorted(
        counts.items(),
        key=lambda item: (
            -item[1],
            item[0],
        ),
    )

    if max_size is not None:
        ordered = ordered[:max_size]

    return tuple(
        token
        for token, _ in ordered
    )
