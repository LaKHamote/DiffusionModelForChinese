"""Serialização de árvores combinadas SWPC-SWWC."""

from dataclasses import dataclass

from src.swpc_swwc.expression import Expression
from src.swpc_swwc.grammar import validate_expression
from src.swpc_swwc.symbols import (
    SWWC_OPERATORS,
    SWPC_OPERATORS,
    MSEQ_OPERATOR,
    LEX_OPERATOR,
    OPEN,
    CLOSE,
    SEPARATOR,
    OPEN_LEX,
    CLOSE_LEX,
)


@dataclass(frozen=True)
class FlatExpression:
    tokens: tuple[str, ...]
    depths: tuple[int, ...]


def flatten(expression: Expression) -> FlatExpression:
    """Valida e serializa uma árvore combinada."""

    validate_expression(expression)

    tokens, depths = _flatten(
        expression,
        depth=0,
    )

    if len(tokens) != len(depths):
        raise ValueError(
            "Quantidade de tokens e depths diferente."
        )

    return FlatExpression(
        tokens=tuple(tokens),
        depths=tuple(depths),
    )


def _flatten(
    expression: Expression,
    depth: int,
) -> tuple[list[str], list[int]]:
    """Serializa recursivamente uma expressão."""

    symbol = expression.symbol

    # Envoltório especial SWWC.
    if symbol == LEX_OPERATOR:
        tokens = [symbol, OPEN_LEX]
        depths = [depth, depth]

        child_tokens, child_depths = _flatten(
            expression.children[0],
            depth=depth + 1,
        )

        tokens.extend(child_tokens)
        depths.extend(child_depths)

        tokens.append(CLOSE_LEX)
        depths.append(depth)

        return tokens, depths

    operators = (
        set(SWWC_OPERATORS)
        | set(SWPC_OPERATORS)
        | {MSEQ_OPERATOR}
    )

    if symbol in operators:

        # Nem todo operador SWPC possui direção.
        # Exemplo real: DT < Nd, LR / < Ys, Ys > >
        tokens = [symbol]
        depths = [depth]

        if expression.direction is not None:
            tokens.append(expression.direction)
            depths.append(depth)

        tokens.append(OPEN)
        depths.append(depth)

        for index, child in enumerate(expression.children):
            if index > 0:
                tokens.append(SEPARATOR)
                depths.append(depth)

            child_tokens, child_depths = _flatten(
                child,
                depth=depth + 1,
            )

            tokens.extend(child_tokens)
            depths.extend(child_depths)

        tokens.append(CLOSE)
        depths.append(depth)

        return tokens, depths

    return [symbol], [depth]
