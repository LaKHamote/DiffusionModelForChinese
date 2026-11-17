import pytest

from src.swpc.expression import Expression
from src.swpc.parser import (
    ParseError,
    parse,
)


def describe_swpc_parser() -> None:

    def context_leaf() -> None:

        def it_parses_an_l1_primitive_without_splitting_it() -> None:
            assert parse(
                ("Gl",)
            ) == Expression(
                "Gl"
            )

        def it_parses_a_simplified_variant_atomically() -> None:
            assert parse(
                ("Tp↓",)
            ) == Expression(
                "Tp↓"
            )

        def it_parses_a_macro_reference_atomically() -> None:
            assert parse(
                ("Cc_4",)
            ) == Expression(
                "Cc_4"
            )

    def context_binary_expression() -> None:

        def it_parses_directional_binary_layout() -> None:
            expression = parse(
                (
                    "TB",
                    "/",
                    "<",
                    "Pf",
                    ",",
                    "Ok",
                    ">",
                )
            )

            assert expression == Expression(
                "TB",
                children=(
                    Expression("Pf"),
                    Expression("Ok"),
                ),
                direction="/",
            )

        def it_parses_binary_layout_without_direction() -> None:
            expression = parse(
                (
                    "DT",
                    "<",
                    "Qr",
                    ",",
                    "Ys",
                    ">",
                )
            )

            assert expression == Expression(
                "DT",
                children=(
                    Expression("Qr"),
                    Expression("Ys"),
                ),
            )

    def context_ternary_expression() -> None:

        def it_parses_tmb() -> None:
            expression = parse(
                (
                    "TMB",
                    "/",
                    "<",
                    "Pf",
                    ",",
                    "Gz",
                    ",",
                    "Jg",
                    ">",
                )
            )

            assert expression == Expression(
                "TMB",
                children=(
                    Expression("Pf"),
                    Expression("Gz"),
                    Expression("Jg"),
                ),
                direction="/",
            )

    def context_variadic_expression() -> None:

        def it_parses_hc_with_multiple_children() -> None:
            expression = parse(
                (
                    "HC",
                    "<",
                    "Dd",
                    ",",
                    "Rr",
                    ",",
                    "Rr",
                    ",",
                    "Rr",
                    ",",
                    "Rr",
                    ">",
                )
            )

            assert expression.symbol == "HC"

            assert len(
                expression.children
            ) == 5

    def context_recursive_expression() -> None:

        def it_parses_the_chu_example() -> None:
            expression = parse(
                (
                    "TB",
                    "‡",
                    "<",
                    "LR",
                    "/",
                    "<",
                    "Ss",
                    ",",
                    "Ss",
                    ">",
                    ",",
                    "Ns",
                    ">",
                )
            )

            assert expression == Expression(
                "TB",
                children=(
                    Expression(
                        "LR",
                        children=(
                            Expression("Ss"),
                            Expression("Ss"),
                        ),
                        direction="/",
                    ),
                    Expression("Ns"),
                ),
                direction="‡",
            )

    def context_invalid_input() -> None:

        def it_rejects_unknown_leaf() -> None:
            with pytest.raises(
                ParseError
            ):
                parse(
                    ("p",)
                )

        def it_rejects_wrong_fixed_arity() -> None:
            with pytest.raises(
                ParseError
            ):
                parse(
                    (
                        "LR",
                        "/",
                        "<",
                        "Kf",
                        ">",
                    )
                )

        def it_rejects_unbalanced_expression() -> None:
            with pytest.raises(
                ParseError
            ):
                parse(
                    (
                        "TB",
                        "/",
                        "<",
                        "Pf",
                        ",",
                        "Ok",
                    )
                )

        def it_rejects_trailing_tokens() -> None:
            with pytest.raises(
                ParseError
            ):
                parse(
                    (
                        "Gl",
                        "Aa",
                    )
                )
