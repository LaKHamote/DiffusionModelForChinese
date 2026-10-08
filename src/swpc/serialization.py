from dataclasses import dataclass

from src.swpc.expression import Expression
from src.swpc.grammar import (
    validate_expression,
)
from src.swpc.symbols import (
    CLOSE,
    OPEN,
    SEPARATOR,
)


@dataclass(frozen=True)
class FlatExpression:
    tokens: tuple[str, ...]
    depths: tuple[int, ...]


def flatten(
    expression: Expression,
) -> FlatExpression:
    validate_expression(
        expression
    )

    tokens, depths = _flatten(
        expression,
        depth=0,
    )

    return FlatExpression(
        tokens=tuple(
            tokens
        ),
        depths=tuple(
            depths
        ),
    )


def _flatten(
    expression: Expression,
    depth: int,
) -> tuple[
    list[str],
    list[int],
]:
    if not expression.children:
        return (
            [
                expression.symbol
            ],
            [
                depth
            ],
        )

    tokens = [
        expression.symbol
    ]

    depths = [
        depth
    ]

    if (
        expression.direction
        is not None
    ):
        tokens.append(
            expression.direction
        )

        depths.append(
            depth
        )

    tokens.append(
        OPEN
    )

    depths.append(
        depth
    )

    for index, child in enumerate(
        expression.children
    ):
        if index > 0:
            tokens.append(
                SEPARATOR
            )

            depths.append(
                depth
            )

        child_tokens, child_depths = (
            _flatten(
                child,
                depth + 1,
            )
        )

        tokens.extend(
            child_tokens
        )

        depths.extend(
            child_depths
        )

    tokens.append(
        CLOSE
    )

    depths.append(
        depth
    )

    return (
        tokens,
        depths,
    )
