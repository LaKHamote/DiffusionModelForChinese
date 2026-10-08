from collections.abc import Sequence

from src.swpc.expression import Expression
from src.swpc.grammar import (
    GrammarError,
    validate_expression,
)
from src.swpc.symbols import (
    CLOSE,
    DIRECTION_MARKERS,
    OPEN,
    SEPARATOR,
    STRUCTURAL_LAYOUTS,
)


STRUCTURAL_LAYOUT_SET = frozenset(
    STRUCTURAL_LAYOUTS
)


class ParseError(ValueError):
    pass


def parse(
    tokens: Sequence[str],
) -> Expression:
    sequence = tuple(
        tokens
    )

    if not sequence:
        raise ParseError(
            "empty structural sequence"
        )

    expression, next_index = _parse_node(
        sequence,
        index=0,
    )

    if next_index != len(
        sequence
    ):
        raise ParseError(
            "trailing tokens after complete "
            "expression: "
            f"{sequence[next_index:]!r}"
        )

    try:
        validate_expression(
            expression
        )
    except GrammarError as error:
        raise ParseError(
            str(error)
        ) from error

    return expression


def _parse_node(
    tokens: tuple[str, ...],
    index: int,
) -> tuple[Expression, int]:
    if index >= len(
        tokens
    ):
        raise ParseError(
            "unexpected end of sequence"
        )

    token = tokens[
        index
    ]

    if token not in STRUCTURAL_LAYOUT_SET:
        return (
            Expression(
                symbol=token
            ),
            index + 1,
        )

    cursor = (
        index + 1
    )

    direction = None

    if (
        cursor < len(tokens)
        and tokens[cursor]
        in DIRECTION_MARKERS
    ):
        direction = tokens[
            cursor
        ]

        cursor += 1

    _expect(
        tokens,
        cursor,
        OPEN,
    )

    cursor += 1

    if (
        cursor < len(tokens)
        and tokens[cursor] == CLOSE
    ):
        raise ParseError(
            f"layout {token!r} "
            "cannot have zero children"
        )

    children = []

    child, cursor = _parse_node(
        tokens,
        cursor,
    )

    children.append(
        child
    )

    while (
        cursor < len(tokens)
        and tokens[cursor]
        == SEPARATOR
    ):
        child, cursor = _parse_node(
            tokens,
            cursor + 1,
        )

        children.append(
            child
        )

    _expect(
        tokens,
        cursor,
        CLOSE,
    )

    return (
        Expression(
            symbol=token,
            children=tuple(
                children
            ),
            direction=direction,
        ),
        cursor + 1,
    )


def _expect(
    tokens: tuple[str, ...],
    index: int,
    expected: str,
) -> None:
    if index >= len(
        tokens
    ):
        raise ParseError(
            f"expected {expected!r}, "
            "reached end of sequence"
        )

    if tokens[index] != expected:
        raise ParseError(
            f"expected {expected!r} "
            f"at position {index}, "
            f"got {tokens[index]!r}"
        )
