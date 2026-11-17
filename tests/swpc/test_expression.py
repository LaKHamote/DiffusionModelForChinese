import pytest

from src.swpc.expression import Expression


def describe_swpc_expression() -> None:

    def context_leaf_expression() -> None:

        def it_has_no_children_or_direction_by_default() -> None:
            expression = Expression(
                symbol="Gl"
            )

            assert (
                expression.symbol
                == "Gl"
            )

            assert (
                expression.children
                == ()
            )

            assert (
                expression.direction
                is None
            )

    def context_structural_expression() -> None:

        def it_preserves_children_and_optional_direction() -> None:
            left = Expression(
                "Pf"
            )

            right = Expression(
                "Ok"
            )

            expression = Expression(
                "TB",
                children=(
                    left,
                    right,
                ),
                direction="/",
            )

            assert (
                expression.children
                == (
                    left,
                    right,
                )
            )

            assert (
                expression.direction
                == "/"
            )

    def context_immutability() -> None:

        def it_is_frozen() -> None:
            expression = Expression(
                "Gl"
            )

            with pytest.raises(
                Exception
            ):
                expression.symbol = "Gm"
