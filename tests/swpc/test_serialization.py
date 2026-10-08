from src.swpc.expression import Expression
from src.swpc.parser import parse
from src.swpc.serialization import (
    FlatExpression,
    flatten,
)


def describe_swpc_serialization() -> None:

    def context_leaf() -> None:

        def it_serializes_a_single_component() -> None:
            expression = Expression(
                "Gl"
            )

            assert flatten(
                expression
            ) == FlatExpression(
                tokens=(
                    "Gl",
                ),
                depths=(
                    0,
                ),
            )

    def context_directional_binary_expression() -> None:

        def it_matches_the_gold_depth_convention() -> None:
            expression = Expression(
                "TB",
                children=(
                    Expression("Pf"),
                    Expression("Ok"),
                ),
                direction="/",
            )

            assert flatten(
                expression
            ) == FlatExpression(
                tokens=(
                    "TB",
                    "/",
                    "<",
                    "Pf",
                    ",",
                    "Ok",
                    ">",
                ),
                depths=(
                    0,
                    0,
                    0,
                    1,
                    0,
                    1,
                    0,
                ),
            )

    def context_expression_without_direction() -> None:

        def it_omits_the_direction_token() -> None:
            expression = Expression(
                "DT",
                children=(
                    Expression("Qr"),
                    Expression("Ys"),
                ),
            )

            assert flatten(
                expression
            ) == FlatExpression(
                tokens=(
                    "DT",
                    "<",
                    "Qr",
                    ",",
                    "Ys",
                    ">",
                ),
                depths=(
                    0,
                    0,
                    1,
                    0,
                    1,
                    0,
                ),
            )

    def context_ternary_expression() -> None:

        def it_matches_the_xuan_example() -> None:
            expression = Expression(
                "TMB",
                children=(
                    Expression("Pf"),
                    Expression("Gz"),
                    Expression("Jg"),
                ),
                direction="/",
            )

            assert flatten(
                expression
            ) == FlatExpression(
                tokens=(
                    "TMB",
                    "/",
                    "<",
                    "Pf",
                    ",",
                    "Gz",
                    ",",
                    "Jg",
                    ">",
                ),
                depths=(
                    0,
                    0,
                    0,
                    1,
                    0,
                    1,
                    0,
                    1,
                    0,
                ),
            )

    def context_recursive_expression() -> None:

        def it_matches_the_chu_depths() -> None:
            expression = Expression(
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

            assert flatten(
                expression
            ) == FlatExpression(
                tokens=(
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
                ),
                depths=(
                    0,
                    0,
                    0,
                    1,
                    1,
                    1,
                    2,
                    1,
                    2,
                    1,
                    0,
                    1,
                    0,
                ),
            )

    def context_macro_and_simplified_variant() -> None:

        def it_keeps_special_leaves_atomic() -> None:
            expression = Expression(
                "LR",
                children=(
                    Expression("Tp↓"),
                    Expression("Cc_4"),
                ),
                direction="/",
            )

            flat = flatten(
                expression
            )

            assert flat.tokens == (
                "LR",
                "/",
                "<",
                "Tp↓",
                ",",
                "Cc_4",
                ">",
            )

    def context_round_trip() -> None:

        def it_round_trips_through_flat_tokens() -> None:
            expression = Expression(
                "TMB",
                children=(
                    Expression("Yd"),
                    Expression("Kf"),
                    Expression(
                        "LMR",
                        children=(
                            Expression("Ee"),
                            Expression("Cg↑"),
                            Expression("Mu"),
                        ),
                        direction="/",
                    ),
                ),
                direction="/",
            )

            flat = flatten(
                expression
            )

            assert parse(
                flat.tokens
            ) == expression
