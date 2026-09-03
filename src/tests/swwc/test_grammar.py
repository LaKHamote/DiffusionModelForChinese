import pytest

from src.swwc.expression import Expression
from src.swwc.grammar import (
    GrammarError,
    is_valid_expression,
    validate_expression,
)
from src.swwc.symbols import (
    ALT_OPERATOR,
    CO_SYN_OPERATOR,
    LEX_OPERATOR,
    PRA_OPERATOR,
    RED_OPERATOR,
    VERIFIED_TAG,
    VC_OPERATOR,
)


def describe_swwc_grammar() -> None:

    def context_leaves() -> None:

        def it_accepts_atomic_and_composite_leaves() -> None:
            assert is_valid_expression(
                Expression("计")
            )
            assert is_valid_expression(
                Expression("计算")
            )

        def it_rejects_direction_on_a_leaf() -> None:
            assert not is_valid_expression(
                Expression(
                    "计",
                    direction="/",
                )
            )

        def it_rejects_reserved_symbols_as_leaves() -> None:
            for symbol in (
                CO_SYN_OPERATOR,
                "<",
                VERIFIED_TAG,
            ):
                assert not is_valid_expression(
                    Expression(symbol)
                )

    def context_binary_operators() -> None:

        def it_accepts_binary_structure() -> None:
            expression = Expression(
                CO_SYN_OPERATOR,
                children=(
                    Expression("计"),
                    Expression("算"),
                ),
                direction="/",
            )

            validate_expression(expression)

        def it_accepts_legacy_vc_as_binary() -> None:
            expression = Expression(
                VC_OPERATOR,
                children=(
                    Expression("解"),
                    Expression("决"),
                ),
                direction="/",
            )

            validate_expression(expression)

        def it_rejects_wrong_arity() -> None:
            expression = Expression(
                CO_SYN_OPERATOR,
                children=(
                    Expression("计"),
                ),
                direction="/",
            )

            with pytest.raises(GrammarError):
                validate_expression(expression)

    def context_unary_operators() -> None:

        def it_accepts_reduplication() -> None:
            expression = Expression(
                RED_OPERATOR,
                children=(
                    Expression("往"),
                ),
                direction="/",
            )

            validate_expression(expression)

        def it_accepts_pra_annotation_wrapper() -> None:
            child = Expression(
                RED_OPERATOR,
                children=(
                    Expression("往"),
                ),
                direction="/",
            )

            expression = Expression(
                PRA_OPERATOR,
                children=(child,),
                direction="/",
            )

            validate_expression(expression)

    def context_lex() -> None:

        def it_accepts_exactly_one_child_without_direction() -> None:
            child = Expression(
                CO_SYN_OPERATOR,
                children=(
                    Expression("合"),
                    Expression("理"),
                ),
                direction="/",
            )

            expression = Expression(
                LEX_OPERATOR,
                children=(child,),
            )

            validate_expression(expression)

        def it_rejects_direction() -> None:
            expression = Expression(
                LEX_OPERATOR,
                children=(Expression("词"),),
                direction="/",
            )

            with pytest.raises(GrammarError):
                validate_expression(expression)

    def context_nary_operators() -> None:

        def it_accepts_one_or_more_children() -> None:
            expression = Expression(
                ALT_OPERATOR,
                children=(
                    Expression("甲"),
                    Expression("乙"),
                    Expression("丙"),
                ),
                direction="/",
            )

            validate_expression(expression)

    def context_recursive_validation() -> None:

        def it_rejects_invalid_nested_child() -> None:
            invalid_child = Expression(
                CO_SYN_OPERATOR,
                children=(Expression("计"),),
                direction="/",
            )

            expression = Expression(
                PRA_OPERATOR,
                children=(invalid_child,),
                direction="/",
            )

            with pytest.raises(GrammarError):
                validate_expression(expression)
