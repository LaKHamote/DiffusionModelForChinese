from dataclasses import dataclass
from typing import cast

from src.swwc.expression import Expression
from src.swwc.grammar import validate_expression
from src.swwc.symbols import (
    CLOSE,
    CLOSE_LEX,
    LEX_OPERATOR,
    OPEN,
    OPEN_LEX,
    SEPARATOR,
)


@dataclass(frozen=True)
class FlatExpression:
    tokens: tuple[str, ...]
    depths: tuple[int, ...]


def flatten(expression: Expression) -> FlatExpression:
    validate_expression(expression)

    tokens, depths = _flatten(
        expression,
        depth=0,
    )

    return FlatExpression(
        tokens=tuple(tokens),
        depths=tuple(depths),
    )


def _flatten(
    expression: Expression,
    depth: int,
) -> tuple[list[str], list[int]]:
    if not expression.children:
        return (
            [expression.symbol],
            [depth],
        )

    if expression.symbol == LEX_OPERATOR:
        child_tokens, child_depths = _flatten(
            expression.children[0],
            depth + 1,
        )

        return (
            [
                expression.symbol,
                OPEN_LEX,
                *child_tokens,
                CLOSE_LEX,
            ],
            [
                depth,
                depth,
                *child_depths,
                depth,
            ],
        )

    direction = cast(
        str,
        expression.direction,
    )

    tokens = [
        expression.symbol,
        direction,
        OPEN,
    ]

    depths = [
        depth,
        depth,
        depth,
    ]

    for index, child in enumerate(
        expression.children
    ):
        if index > 0:
            tokens.append(SEPARATOR)
            depths.append(depth)

        child_tokens, child_depths = _flatten(
            child,
            depth + 1,
        )

        tokens.extend(child_tokens)
        depths.extend(child_depths)

    tokens.append(CLOSE)
    depths.append(depth)

    return tokens, depths
