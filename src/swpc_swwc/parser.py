"""Parser das sequências estruturais combinadas SWPC-SWWC."""

from collections.abc import Sequence

from src.swpc_swwc.expression import Expression
from src.swpc_swwc.grammar import (
    GrammarError,
    validate_expression,
)
from src.swpc_swwc.symbols import (
    SWWC_OPERATORS,
    SWPC_OPERATORS,
    MSEQ_OPERATOR,
    LEX_OPERATOR,
    DIRECTION_MARKERS,
    OPEN,
    CLOSE,
    SEPARATOR,
    OPEN_LEX,
    CLOSE_LEX,
    END_TOKEN,
)


class ParseError(ValueError):
    """Sequência estrutural combinada inválida."""


_RESERVED = {
    *SWWC_OPERATORS,
    *SWPC_OPERATORS,
    MSEQ_OPERATOR,
    *DIRECTION_MARKERS,
    OPEN,
    CLOSE,
    SEPARATOR,
    OPEN_LEX,
    CLOSE_LEX,
    END_TOKEN,
}


def parse(tokens: Sequence[str]) -> Expression:
    """Interpreta uma sequência combinada sem END."""

    sequence = tuple(tokens)

    if not sequence:
        raise ParseError("empty structural sequence")

    expression, next_index = _parse_node(
        sequence,
        index=0,
        layer="swwc",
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


def _expect(tokens, index, expected):
    if index >= len(tokens):
        raise ParseError(
            f"expected {expected!r}, reached end of sequence"
        )

    if tokens[index] != expected:
        raise ParseError(
            f"expected {expected!r} at position {index}, "
            f"got {tokens[index]!r}"
        )


def _parse_node(
    tokens: tuple[str, ...],
    index: int,
    layer: str,
) -> tuple[Expression, int]:

    if index >= len(tokens):
        raise ParseError("unexpected end of sequence")

    token = tokens[index]

    # Envoltório especial SWWC: LEX [ expression ].
    if layer == "swwc" and token == LEX_OPERATOR:
        _expect(tokens, index + 1, OPEN_LEX)

        child, next_index = _parse_node(
            tokens,
            index + 2,
            layer="swwc",
        )

        _expect(tokens, next_index, CLOSE_LEX)

        return (
            Expression(
                symbol=LEX_OPERATOR,
                children=(child,),
            ),
            next_index + 1,
        )

    # Operadores morfológicos SWWC.
    if layer == "swwc" and token in SWWC_OPERATORS:
        child_layer = "swwc"
        direction_required = True

    # MSEQ: transição da camada SWWC para SWPC.
    elif layer == "swwc" and token == MSEQ_OPERATOR:
        child_layer = "swpc"
        direction_required = True

    # Operadores gráficos SWPC.
    elif token in SWPC_OPERATORS:
        child_layer = "swpc"
        direction_required = False

    else:
        if token in _RESERVED:
            raise ParseError(
                f"unexpected token {token!r} "
                f"at position {index}"
            )

        return Expression(symbol=token), index + 1

    # Alguns operadores SWPC não possuem direção.
    #
    # Exemplo:
    # DT < Nd, LR / < Ys, Ys > >
    #
    # Os operadores SWWC e MSEQ continuam exigindo direção.

    direction = None
    open_index = index + 1

    if open_index >= len(tokens):
        raise ParseError(
            f"incomplete operator expression at position {index}"
        )

    if tokens[open_index] in DIRECTION_MARKERS:
        direction = tokens[open_index]
        open_index += 1

    elif direction_required:
        raise ParseError(
            f"operator {token!r} at position {index} "
            "requires a direction"
        )

    _expect(tokens, open_index, OPEN)

    children = []
    next_index = open_index + 1

    child, next_index = _parse_node(
        tokens,
        next_index,
        layer=child_layer,
    )
    children.append(child)

    while (
        next_index < len(tokens)
        and tokens[next_index] == SEPARATOR
    ):
        child, next_index = _parse_node(
            tokens,
            next_index + 1,
            layer=child_layer,
        )
        children.append(child)

    _expect(tokens, next_index, CLOSE)

    return (
        Expression(
            symbol=token,
            children=tuple(children),
            direction=direction,
        ),
        next_index + 1,
    )
