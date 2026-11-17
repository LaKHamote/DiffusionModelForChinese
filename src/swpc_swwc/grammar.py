"""Validação contextual da gramática combinada SWPC-SWWC."""

from src.swwc.expression import Expression as SWWCExpression
from src.swwc.grammar import validate_expression as validate_swwc

from src.swpc.expression import Expression as SWPCExpression
from src.swpc.grammar import validate_expression as validate_swpc

from src.swpc_swwc.expression import Expression
from src.swpc_swwc.symbols import (
    SWWC_OPERATORS,
    SWPC_OPERATORS,
    MSEQ_OPERATOR,
    MSEQ_DIRECTION,
)


class GrammarError(ValueError):
    """Estrutura combinada inválida."""


# Folha temporária usada somente para verificar a gramática SWWC.
# Nunca aparece na sequência combinada final.
SWWC_PLACEHOLDER = "中"


def _to_swpc(node: Expression) -> SWPCExpression:
    """Converte e verifica uma subárvore exclusivamente SWPC."""

    if node.symbol in SWWC_OPERATORS:
        raise GrammarError(
            f"Operador SWWC dentro de subárvore SWPC: {node.symbol}"
        )

    if node.symbol == MSEQ_OPERATOR:
        raise GrammarError(
            "MSEQ não pode aparecer dentro de uma árvore SWPC."
        )

    return SWPCExpression(
        symbol=node.symbol,
        direction=node.direction,
        children=tuple(
            _to_swpc(child)
            for child in node.children
        ),
    )


def _validate_swpc(node: Expression) -> None:
    """Usa o validador original do domínio SWPC."""

    swpc_tree = _to_swpc(node)

    try:
        validate_swpc(swpc_tree)
    except ValueError as error:
        raise GrammarError(
            f"Subárvore SWPC inválida: {error}"
        ) from error


def _to_swwc_skeleton(node: Expression) -> SWWCExpression:
    """Valida os níveis SWPC e reconstrói o esqueleto SWWC.

    Cada árvore SWPC ou MSEQ é substituída temporariamente
    por uma folha SWWC, preservando operadores e aridades.
    """

    if node.symbol == MSEQ_OPERATOR:
        if node.direction != MSEQ_DIRECTION:
            raise GrammarError(
                "MSEQ deve utilizar a direção '/'."
            )

        if len(node.children) < 2:
            raise GrammarError(
                "MSEQ exige pelo menos dois caracteres."
            )

        for child in node.children:
            _validate_swpc(child)

        return SWWCExpression(symbol=SWWC_PLACEHOLDER)

    if node.symbol in SWPC_OPERATORS:
        _validate_swpc(node)
        return SWWCExpression(symbol=SWWC_PLACEHOLDER)

    if node.symbol in SWWC_OPERATORS:
        return SWWCExpression(
            symbol=node.symbol,
            direction=node.direction,
            children=tuple(
                _to_swwc_skeleton(child)
                for child in node.children
            ),
        )

    # Uma folha final deve ser uma primitiva SWPC válida.
    # Não aceitamos morfemas chineses não expandidos.
    _validate_swpc(node)

    return SWWCExpression(symbol=SWWC_PLACEHOLDER)


def validate_expression(expression: Expression) -> None:
    """Valida a árvore combinada inteira."""

    if not isinstance(expression, Expression):
        raise GrammarError(
            "A raiz deve ser uma Expression SWPC-SWWC."
        )

    skeleton = _to_swwc_skeleton(expression)

    try:
        validate_swwc(skeleton)
    except ValueError as error:
        raise GrammarError(
            f"Estrutura SWWC inválida: {error}"
        ) from error


def is_valid_expression(expression: Expression) -> bool:
    """Retorna True somente para árvores combinadas válidas."""

    try:
        validate_expression(expression)
    except (GrammarError, ValueError):
        return False

    return True
