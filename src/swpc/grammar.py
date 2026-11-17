from src.swpc.expression import Expression
from src.swpc.primitives import (
    is_macro_reference,
    is_primitive_code,
    is_simplified_variant,
)
from src.swpc.symbols import (
    BINARY_LAYOUTS,
    DIRECTION_MARKERS,
    STRUCTURAL_LAYOUTS,
    TERNARY_LAYOUTS,
    VARIADIC_LAYOUTS,
)


BINARY_LAYOUT_SET = frozenset(
    BINARY_LAYOUTS
)

TERNARY_LAYOUT_SET = frozenset(
    TERNARY_LAYOUTS
)

VARIADIC_LAYOUT_SET = frozenset(
    VARIADIC_LAYOUTS
)

STRUCTURAL_LAYOUT_SET = frozenset(
    STRUCTURAL_LAYOUTS
)


assert (
    BINARY_LAYOUT_SET
    | TERNARY_LAYOUT_SET
    | VARIADIC_LAYOUT_SET
    == STRUCTURAL_LAYOUT_SET
)

assert BINARY_LAYOUT_SET.isdisjoint(
    TERNARY_LAYOUT_SET
)

assert BINARY_LAYOUT_SET.isdisjoint(
    VARIADIC_LAYOUT_SET
)

assert TERNARY_LAYOUT_SET.isdisjoint(
    VARIADIC_LAYOUT_SET
)


class GrammarError(ValueError):
    pass


def is_leaf_symbol(
    symbol: str,
) -> bool:
    return (
        is_primitive_code(
            symbol
        )
        or is_simplified_variant(
            symbol
        )
        or is_macro_reference(
            symbol
        )
    )


def validate_expression(
    expression: Expression,
) -> None:
    _validate_expression(
        expression,
        path="root",
    )


def is_valid_expression(
    expression: Expression,
) -> bool:
    try:
        validate_expression(
            expression
        )
    except GrammarError:
        return False

    return True


def _validate_expression(
    expression: Expression,
    path: str,
) -> None:
    if not isinstance(
        expression,
        Expression,
    ):
        raise GrammarError(
            f"{path}: expected Expression"
        )

    if (
        not isinstance(
            expression.symbol,
            str,
        )
        or not expression.symbol
    ):
        raise GrammarError(
            f"{path}: symbol must be a non-empty string"
        )

    child_count = len(
        expression.children
    )

    if child_count == 0:
        if expression.direction is not None:
            raise GrammarError(
                f"{path}: leaf cannot have a direction"
            )

        if not is_leaf_symbol(
            expression.symbol
        ):
            raise GrammarError(
                f"{path}: invalid SWPC leaf "
                f"{expression.symbol!r}"
            )

        return

    if (
        expression.symbol
        not in STRUCTURAL_LAYOUT_SET
    ):
        raise GrammarError(
            f"{path}: unknown structural layout "
            f"{expression.symbol!r}"
        )

    if (
        expression.direction is not None
        and expression.direction
        not in DIRECTION_MARKERS
    ):
        raise GrammarError(
            f"{path}: invalid direction "
            f"{expression.direction!r}"
        )

    if (
        expression.symbol
        in BINARY_LAYOUT_SET
        and child_count != 2
    ):
        raise GrammarError(
            f"{path}: layout "
            f"{expression.symbol!r} "
            "expects 2 children, "
            f"got {child_count}"
        )

    if (
        expression.symbol
        in TERNARY_LAYOUT_SET
        and child_count != 3
    ):
        raise GrammarError(
            f"{path}: layout "
            f"{expression.symbol!r} "
            "expects 3 children, "
            f"got {child_count}"
        )

    if (
        expression.symbol
        in VARIADIC_LAYOUT_SET
        and child_count < 2
    ):
        raise GrammarError(
            f"{path}: variadic layout "
            f"{expression.symbol!r} "
            "expects at least 2 children, "
            f"got {child_count}"
        )

    for index, child in enumerate(
        expression.children
    ):
        _validate_expression(
            child,
            path=f"{path}.{index}",
        )
