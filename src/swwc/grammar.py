from src.swwc.expression import Expression
from src.swwc.symbols import (
    ALT_OPERATOR,
    COMPLEMENT_OPERATORS,
    CO_OPERATOR,
    CO_SUBTYPES,
    DISJ_OPERATOR,
    LEX_OPERATOR,
    MH_OPERATOR,
    MH_SUBTYPES,
    PRA_OPERATOR,
    PRE_OPERATOR,
    RED_OPERATOR,
    RED_SUBTYPES,
    REP_OPERATOR,
    SP_OPERATOR,
    SUF_OPERATOR,
    SUPPORTED_OPERATORS,
    SWWC_RESERVED_SYMBOLS,
    TRY_OPERATOR,
    UNF_OPERATOR,
    VC_OPERATOR,
    VO_OPERATOR,
    DIRECTION_MARKERS,
)


BINARY_OPERATORS = frozenset(
    (
        CO_OPERATOR,
        MH_OPERATOR,
        VO_OPERATOR,
        SP_OPERATOR,
        PRE_OPERATOR,
        SUF_OPERATOR,
    )
    + CO_SUBTYPES
    + MH_SUBTYPES
    + COMPLEMENT_OPERATORS
    + (
        TRY_OPERATOR,
        REP_OPERATOR,
        DISJ_OPERATOR,
        VC_OPERATOR,
    )
)

UNARY_OPERATORS = frozenset(
    (RED_OPERATOR,)
    + RED_SUBTYPES
    + (PRA_OPERATOR,)
)

NARY_OPERATORS = frozenset(
    (
        UNF_OPERATOR,
        ALT_OPERATOR,
    )
)

GRAMMAR_OPERATORS = (
    BINARY_OPERATORS
    | UNARY_OPERATORS
    | NARY_OPERATORS
    | {LEX_OPERATOR}
)

assert GRAMMAR_OPERATORS == frozenset(SUPPORTED_OPERATORS)


class GrammarError(ValueError):
    pass


def validate_expression(expression: Expression) -> None:
    _validate_expression(expression, path="root")


def is_valid_expression(expression: Expression) -> bool:
    try:
        validate_expression(expression)
    except GrammarError:
        return False
    return True


def _validate_expression(
    expression: Expression,
    path: str,
) -> None:
    if not isinstance(expression, Expression):
        raise GrammarError(
            f"{path}: expected Expression"
        )

    if (
        not isinstance(expression.symbol, str)
        or not expression.symbol
    ):
        raise GrammarError(
            f"{path}: symbol must be a non-empty string"
        )

    child_count = len(expression.children)

    if child_count == 0:
        if expression.direction is not None:
            raise GrammarError(
                f"{path}: leaf cannot have a direction"
            )

        if expression.symbol in SWWC_RESERVED_SYMBOLS:
            raise GrammarError(
                f"{path}: {expression.symbol!r} cannot be used as a leaf"
            )

        return

    if expression.symbol not in SUPPORTED_OPERATORS:
        raise GrammarError(
            f"{path}: unknown structural operator "
            f"{expression.symbol!r}"
        )

    if expression.symbol == LEX_OPERATOR:
        if expression.direction is not None:
            raise GrammarError(
                f"{path}: LEX cannot have a direction"
            )

        if child_count != 1:
            raise GrammarError(
                f"{path}: LEX expects 1 child, "
                f"got {child_count}"
            )

    else:
        if expression.direction not in DIRECTION_MARKERS:
            raise GrammarError(
                f"{path}: operator {expression.symbol!r} "
                "requires a valid direction"
            )

        if (
            expression.symbol in BINARY_OPERATORS
            and child_count != 2
        ):
            raise GrammarError(
                f"{path}: operator {expression.symbol!r} "
                f"expects 2 children, got {child_count}"
            )

        if (
            expression.symbol in UNARY_OPERATORS
            and child_count != 1
        ):
            raise GrammarError(
                f"{path}: operator {expression.symbol!r} "
                f"expects 1 child, got {child_count}"
            )

        if (
            expression.symbol in NARY_OPERATORS
            and child_count < 1
        ):
            raise GrammarError(
                f"{path}: operator {expression.symbol!r} "
                "expects at least 1 child"
            )

    for index, child in enumerate(expression.children):
        _validate_expression(
            child,
            path=f"{path}.{index}",
        )
