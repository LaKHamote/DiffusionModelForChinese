from collections.abc import Mapping
from typing import Any

from src.swwc.expression import Expression
from src.swwc.grammar import GrammarError, validate_expression
from src.swwc.symbols import (
    CO_SYN_OPERATOR,
    DIRECTION_MARKERS,
    LEX_OPERATOR,
    MH_OPERATOR,
    PRE_OPERATOR,
    SUPPORTED_OPERATORS,
)


CHAR_OPERATOR = "Char"

OPERATOR_REPLACEMENTS = {
    "CO--SYN": CO_SYN_OPERATOR,
}

DEGENERATE_WRAPPER_OPERATORS = frozenset(
    (
        MH_OPERATOR,
        PRE_OPERATOR,
    )
)


class RawTreeError(ValueError):
    pass


def from_dict(
    node: Mapping[str, Any],
    *,
    default_direction: str | None = None,
    compatibility_mode: bool = False,
) -> Expression:
    _validate_default_direction(default_direction)

    expression = _from_dict(
        node,
        default_direction=default_direction,
        compatibility_mode=compatibility_mode,
    )

    try:
        validate_expression(expression)
    except GrammarError as error:
        raise RawTreeError(str(error)) from error

    return expression


def _from_dict(
    node: Mapping[str, Any],
    *,
    default_direction: str | None,
    compatibility_mode: bool,
) -> Expression:
    if not isinstance(node, Mapping):
        raise RawTreeError(
            f"raw SWWC node must be a mapping, "
            f"got {type(node).__name__}"
        )

    raw_operator = node.get("op")

    if raw_operator is None:
        return _parse_leaf(node)

    if not isinstance(raw_operator, str):
        raise RawTreeError(
            "raw operator must be a string"
        )

    operator = _normalize_operator(
        raw_operator,
        compatibility_mode=compatibility_mode,
    )

    if operator == CHAR_OPERATOR:
        return _parse_leaf(node)

    if operator not in SUPPORTED_OPERATORS:
        raise RawTreeError(
            f"unknown raw operator {raw_operator!r}"
        )

    if _is_degenerate_wrapper(node, operator):
        if not compatibility_mode:
            raise RawTreeError(
                f"degenerate {operator!r} wrapper "
                "requires compatibility_mode=True"
            )

        return _from_dict(
            node["arg"],
            default_direction=default_direction,
            compatibility_mode=compatibility_mode,
        )

    if operator == LEX_OPERATOR:
        return _parse_lex(
            node,
            default_direction=default_direction,
            compatibility_mode=compatibility_mode,
        )

    children = _parse_children(
        node,
        default_direction=default_direction,
        compatibility_mode=compatibility_mode,
    )

    direction = node.get("delim")

    if direction in (None, ""):
        direction = default_direction

    if direction not in DIRECTION_MARKERS:
        if direction is None:
            raise RawTreeError(
                f"operator {operator!r} has no direction"
            )

        raise RawTreeError(
            f"invalid direction {direction!r} "
            f"for operator {operator!r}"
        )

    return Expression(
        symbol=operator,
        children=children,
        direction=direction,
    )


def _parse_leaf(
    node: Mapping[str, Any],
) -> Expression:
    if "v" not in node:
        raise RawTreeError(
            "leaf node must contain 'v'"
        )

    value = node["v"]

    if not isinstance(value, str) or not value:
        raise RawTreeError(
            "leaf value must be a non-empty string"
        )

    return Expression(
        symbol=value,
    )


def _parse_lex(
    node: Mapping[str, Any],
    *,
    default_direction: str | None,
    compatibility_mode: bool,
) -> Expression:
    if "expr" not in node:
        raise RawTreeError(
            "LEX node must contain 'expr'"
        )

    if any(
        key in node
        for key in ("l", "r", "arg", "args")
    ):
        raise RawTreeError(
            "LEX node cannot contain "
            "'l', 'r', 'arg', or 'args'"
        )

    if node.get("delim") not in (None, ""):
        raise RawTreeError(
            "LEX node cannot contain a direction"
        )

    child = _from_dict(
        node["expr"],
        default_direction=default_direction,
        compatibility_mode=compatibility_mode,
    )

    return Expression(
        symbol=LEX_OPERATOR,
        children=(child,),
    )


def _parse_children(
    node: Mapping[str, Any],
    *,
    default_direction: str | None,
    compatibility_mode: bool,
) -> tuple[Expression, ...]:
    has_left = "l" in node
    has_right = "r" in node
    has_arg = "arg" in node
    has_args = "args" in node

    if has_left != has_right:
        raise RawTreeError(
            "binary node must contain both 'l' and 'r'"
        )

    shape_count = (
        int(has_left and has_right)
        + int(has_arg)
        + int(has_args)
    )

    if shape_count != 1:
        raise RawTreeError(
            "structural node must use exactly one of "
            "'l/r', 'arg', or 'args'"
        )

    if has_left:
        return (
            _from_dict(
                node["l"],
                default_direction=default_direction,
                compatibility_mode=compatibility_mode,
            ),
            _from_dict(
                node["r"],
                default_direction=default_direction,
                compatibility_mode=compatibility_mode,
            ),
        )

    if has_arg:
        return (
            _from_dict(
                node["arg"],
                default_direction=default_direction,
                compatibility_mode=compatibility_mode,
            ),
        )

    args = node["args"]

    if (
        not isinstance(args, (list, tuple))
        or not args
    ):
        raise RawTreeError(
            "'args' must be a non-empty sequence"
        )

    return tuple(
        _from_dict(
            child,
            default_direction=default_direction,
            compatibility_mode=compatibility_mode,
        )
        for child in args
    )


def _normalize_operator(
    operator: str,
    *,
    compatibility_mode: bool,
) -> str:
    if (
        compatibility_mode
        and operator in OPERATOR_REPLACEMENTS
    ):
        return OPERATOR_REPLACEMENTS[operator]

    return operator


def _is_degenerate_wrapper(
    node: Mapping[str, Any],
    operator: str,
) -> bool:
    return (
        operator in DEGENERATE_WRAPPER_OPERATORS
        and "arg" in node
        and "l" not in node
        and "r" not in node
        and "args" not in node
        and "expr" not in node
    )


def _validate_default_direction(
    direction: str | None,
) -> None:
    if (
        direction is not None
        and direction not in DIRECTION_MARKERS
    ):
        raise RawTreeError(
            f"invalid default direction {direction!r}"
        )
