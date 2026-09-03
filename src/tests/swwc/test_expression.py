import pytest

from src.swwc.expression import Expression


def describe_expression() -> None:

    def context_leaf_expression() -> None:

        def it_has_no_children_or_direction_by_default() -> None:
            expression = Expression(
                symbol="计算",
            )

            assert expression.symbol == "计算"
            assert expression.children == ()
            assert expression.direction is None

    def context_structural_expression() -> None:

        def it_preserves_children_and_direction() -> None:
            left = Expression("计")
            right = Expression("算")

            expression = Expression(
                symbol="CO-SYN",
                children=(left, right),
                direction="/",
            )

            assert expression.children == (
                left,
                right,
            )
            assert expression.direction == "/"

    def context_immutability() -> None:

        def it_is_frozen() -> None:
            expression = Expression("计")

            with pytest.raises(Exception):
                expression.symbol = "算"
