import pytest

from src.swpc.expression import Expression
from src.swpc.grammar import (
    GrammarError,
    is_leaf_symbol,
    is_valid_expression,
    validate_expression,
)


def describe_swpc_grammar() -> None:

    def context_leaves() -> None:

        def it_accepts_l1_primitives() -> None:
            assert is_leaf_symbol(
                "Gl"
            )

            assert is_valid_expression(
                Expression(
                    "Gl"
                )
            )

        def it_accepts_simplified_variants() -> None:
            assert is_leaf_symbol(
                "Tp↓"
            )

            assert is_leaf_symbol(
                "Cg↑"
            )

        def it_accepts_macro_references() -> None:
            assert is_leaf_symbol(
                "Cc_4"
            )

        @pytest.mark.parametrize(
            "token",
            (
                "p",
                "GZ",
                "K",
                "",
                "TB‡",
                "SG",
                "END",
            ),
        )
        def it_rejects_unknown_or_model_tokens_as_leaves(
            token: str,
        ) -> None:
            assert not is_leaf_symbol(
                token
            )

        def it_rejects_direction_on_a_leaf() -> None:
            expression = Expression(
                "Gl",
                direction="/",
            )

            with pytest.raises(
                GrammarError
            ):
                validate_expression(
                    expression
                )

    def context_binary_layouts() -> None:

        def it_accepts_two_children_with_direction() -> None:
            expression = Expression(
                "LR",
                children=(
                    Expression("Kf"),
                    Expression("Gm"),
                ),
                direction="/",
            )

            validate_expression(
                expression
            )

        def it_accepts_two_children_without_direction() -> None:
            expression = Expression(
                "DT",
                children=(
                    Expression("Qr"),
                    Expression("Ys"),
                ),
            )

            validate_expression(
                expression
            )

        def it_rejects_wrong_arity() -> None:
            expression = Expression(
                "LR",
                children=(
                    Expression("Kf"),
                ),
                direction="/",
            )

            with pytest.raises(
                GrammarError
            ):
                validate_expression(
                    expression
                )

    def context_ternary_layouts() -> None:

        def it_accepts_three_children() -> None:
            expression = Expression(
                "TMB",
                children=(
                    Expression("Pf"),
                    Expression("Gz"),
                    Expression("Jg"),
                ),
                direction="/",
            )

            validate_expression(
                expression
            )

        def it_rejects_two_children() -> None:
            expression = Expression(
                "TMB",
                children=(
                    Expression("Pf"),
                    Expression("Gz"),
                ),
                direction="/",
            )

            with pytest.raises(
                GrammarError
            ):
                validate_expression(
                    expression
                )

    def context_variadic_hc() -> None:

        def it_accepts_three_children() -> None:
            expression = Expression(
                "HC",
                children=(
                    Expression("Ec"),
                    Expression("Dd"),
                    Expression("Ys"),
                ),
            )

            validate_expression(
                expression
            )

        def it_accepts_six_children() -> None:
            expression = Expression(
                "HC",
                children=(
                    Expression("Wd"),
                    Expression("Gz"),
                    Expression("Ll"),
                    Expression("Gz"),
                    Expression("Ll"),
                    Expression("Gz"),
                ),
            )

            validate_expression(
                expression
            )

        def it_rejects_only_one_child() -> None:
            expression = Expression(
                "HC",
                children=(
                    Expression("Ec"),
                ),
            )

            with pytest.raises(
                GrammarError
            ):
                validate_expression(
                    expression
                )

    def context_direction() -> None:

        def it_accepts_forward_and_reverse_markers() -> None:
            for direction in (
                "/",
                "‡",
            ):
                expression = Expression(
                    "TB",
                    children=(
                        Expression("Pf"),
                        Expression("Ok"),
                    ),
                    direction=direction,
                )

                validate_expression(
                    expression
                )

        def it_rejects_unknown_direction() -> None:
            expression = Expression(
                "TB",
                children=(
                    Expression("Pf"),
                    Expression("Ok"),
                ),
                direction="?",
            )

            with pytest.raises(
                GrammarError
            ):
                validate_expression(
                    expression
                )

    def context_recursive_validation() -> None:

        def it_rejects_an_invalid_nested_child() -> None:
            invalid = Expression(
                "LR",
                children=(
                    Expression("Ss"),
                ),
                direction="/",
            )

            expression = Expression(
                "TB",
                children=(
                    invalid,
                    Expression("Ns"),
                ),
            )

            with pytest.raises(
                GrammarError
            ):
                validate_expression(
                    expression
                )
