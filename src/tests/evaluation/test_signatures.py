from src.evaluation.signatures import (
    LEAF,
    structural_signature,
)
from src.swwc.expression import Expression


def describe_structural_signature() -> None:

    def context_lexical_abstraction() -> None:

        def it_ignores_leaf_identity() -> None:
            first = Expression(
                "CO-SYN",
                children=(
                    Expression("计"),
                    Expression("算"),
                ),
                direction="/",
            )

            second = Expression(
                "CO-SYN",
                children=(
                    Expression("合"),
                    Expression("理"),
                ),
                direction="/",
            )

            assert (
                structural_signature(first)
                == structural_signature(second)
            )

        def it_replaces_leaves_with_leaf_symbol() -> None:
            signature = structural_signature(
                Expression("计算")
            )

            assert signature.symbol == LEAF

    def context_structure() -> None:

        def it_preserves_operator_identity() -> None:
            co = Expression(
                "CO",
                children=(
                    Expression("甲"),
                    Expression("乙"),
                ),
                direction="/",
            )

            mh = Expression(
                "MH",
                children=(
                    Expression("甲"),
                    Expression("乙"),
                ),
                direction="/",
            )

            assert (
                structural_signature(co)
                != structural_signature(mh)
            )

        def it_preserves_direction() -> None:
            forward = Expression(
                "CO",
                children=(
                    Expression("甲"),
                    Expression("乙"),
                ),
                direction="/",
            )

            reverse = Expression(
                "CO",
                children=(
                    Expression("甲"),
                    Expression("乙"),
                ),
                direction="‡",
            )

            assert (
                structural_signature(forward)
                != structural_signature(reverse)
            )
