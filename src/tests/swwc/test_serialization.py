from src.swwc.expression import Expression
from src.swwc.serialization import (
    FlatExpression,
    flatten,
)


def describe_swwc_serialization() -> None:

    def context_binary_expression() -> None:

        def it_serializes_tokens_and_depths() -> None:
            expression = Expression(
                "CO-SYN",
                children=(
                    Expression("计"),
                    Expression("算"),
                ),
                direction="/",
            )

            assert flatten(expression) == FlatExpression(
                tokens=(
                    "CO-SYN",
                    "/",
                    "<",
                    "计",
                    ",",
                    "算",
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

    def context_lex_expression() -> None:

        def it_increases_depth_inside_lex() -> None:
            child = Expression(
                "CO-SYN",
                children=(
                    Expression("合"),
                    Expression("理"),
                ),
                direction="/",
            )

            expression = Expression(
                "LEX",
                children=(child,),
            )

            flat = flatten(expression)

            assert flat.tokens == (
                "LEX",
                "[",
                "CO-SYN",
                "/",
                "<",
                "合",
                ",",
                "理",
                ">",
                "]",
            )

            assert flat.depths == (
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
            )

    def context_recursive_expression() -> None:

        def it_matches_the_gold_depth_convention() -> None:
            co = Expression(
                "CO",
                children=(
                    Expression("来"),
                    Expression("越"),
                ),
                direction="/",
            )

            rep = Expression(
                "REP",
                children=(
                    Expression("越"),
                    co,
                ),
                direction="/",
            )

            expression = Expression(
                "PRA",
                children=(rep,),
                direction="/",
            )

            flat = flatten(expression)

            assert flat.depths == (
                0,
                0,
                0,
                1,
                1,
                1,
                2,
                1,
                2,
                2,
                2,
                3,
                2,
                3,
                2,
                1,
                0,
            )
