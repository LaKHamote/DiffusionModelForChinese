from collections.abc import Sequence

from src.swwc.expression import Expression
from src.swwc.grammar import GrammarError, validate_expression
from src.swwc.symbols import (
    CLOSE,
    CLOSE_LEX,
    DIRECTION_MARKERS,
    LEX_OPERATOR,
    OPEN,
    OPEN_LEX,
    SEPARATOR,
    SUPPORTED_OPERATORS,
    SWWC_RESERVED_SYMBOLS,
)


class ParseError(ValueError):
    pass


def parse(tokens: Sequence[str]) -> Expression:
    sequence = tuple(tokens)

    if not sequence:
        raise ParseError(
            "empty structural sequence"
        )

    expression, next_index = _parse_node(
        sequence,
        index=0,
    )

    if next_index != len(sequence):
        raise ParseError(
            "trailing tokens after complete expression: "
            f"{sequence[next_index:]!r}"
        )

    try:
        validate_expression(expression)
    except GrammarError as error:
        raise ParseError(str(error)) from error

    return expression


def _parse_node(
    tokens: tuple[str, ...],
    index: int,
) -> tuple[Expression, int]:
    if index >= len(tokens):
        raise ParseError(
            "unexpected end of sequence"
        )

    token = tokens[index]

    if token == LEX_OPERATOR:
        _expect(
            tokens,
            index + 1,
            OPEN_LEX,
        )

        child, next_index = _parse_node(
            tokens,
            index + 2,
        )

        _expect(
            tokens,
            next_index,
            CLOSE_LEX,
        )

        return (
            Expression(
                symbol=LEX_OPERATOR,
                children=(child,),
            ),
            next_index + 1,
        )

    if token in SUPPORTED_OPERATORS:
        if index + 2 >= len(tokens):
            raise ParseError(
                f"incomplete operator expression "
                f"at position {index}"
            )

        direction = tokens[index + 1]

        if direction not in DIRECTION_MARKERS:
            raise ParseError(
                f"operator {token!r} at position {index} "
                "is not followed by a valid direction"
            )

        _expect(
            tokens,
            index + 2,
            OPEN,
        )

        children = []
        next_index = index + 3

        child, next_index = _parse_node(
            tokens,
            next_index,
        )
        children.append(child)

        while (
            next_index < len(tokens)
            and tokens[next_index] == SEPARATOR
        ):
            child, next_index = _parse_node(
                tokens,
                next_index + 1,
            )
            children.append(child)

        _expect(
            tokens,
            next_index,
            CLOSE,
        )

        return (
            Expression(
                symbol=token,
                children=tuple(children),
                direction=direction,
            ),
            next_index + 1,
        )

    if token in SWWC_RESERVED_SYMBOLS:
        raise ParseError(
            f"unexpected token {token!r} "
            f"at position {index}"
        )

    return (
        Expression(symbol=token),
        index + 1,
    )


def _expect(
    tokens: tuple[str, ...],
    index: int,
    expected: str,
) -> None:
    if index >= len(tokens):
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
