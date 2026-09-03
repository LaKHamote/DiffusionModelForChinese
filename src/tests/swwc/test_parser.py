import pytest

from src.swwc.expression import Expression
from src.swwc.parser import ParseError, parse


def describe_swwc_parser() -> None:

    def context_leaf() -> None:

        def it_parses_composite_leaf_without_splitting_it() -> None:
            assert parse(("计算",)) == Expression(
                "计算"
            )

    def context_binary_expression() -> None:

        def it_parses_binary_operator() -> None:
            expression = parse(
                (
                    "CO-SYN",
                    "/",
                    "<",
                    "计",
                    ",",
                    "算",
                    ">",
                )
            )

            assert expression == Expression(
                "CO-SYN",
                children=(
                    Expression("计"),
                    Expression("算"),
                ),
                direction="/",
            )

    def context_lex() -> None:

        def it_parses_lex_wrapper() -> None:
            expression = parse(
                (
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
            )

            assert expression.symbol == "LEX"
            assert expression.direction is None
            assert expression.children[0].symbol == "CO-SYN"

    def context_recursive_gold_structure() -> None:

        def it_parses_the_yuelaiyue_structure() -> None:
            expression = parse(
                (
                    "PRA",
                    "/",
                    "<",
                    "REP",
                    "/",
                    "<",
                    "越",
                    ",",
                    "CO",
                    "/",
                    "<",
                    "来",
                    ",",
                    "越",
                    ">",
                    ">",
                    ">",
                )
            )

            assert expression.symbol == "PRA"
            assert expression.children[0].symbol == "REP"
            assert (
                expression.children[0]
                .children[1]
                .symbol
                == "CO"
            )

    def context_invalid_input() -> None:

        def it_rejects_unbalanced_expression() -> None:
            with pytest.raises(ParseError):
                parse(
                    (
                        "CO-SYN",
                        "/",
                        "<",
                        "计",
                        ",",
                        "算",
                    )
                )

        def it_rejects_trailing_tokens() -> None:
            with pytest.raises(ParseError):
                parse(
                    (
                        "CO-SYN",
                        "/",
                        "<",
                        "计",
                        ",",
                        "算",
                        ">",
                        "额外",
                    )
                )
