from src.evaluation.metrics import (
    sequence_exact_match,
    structural_match,
    structurally_valid,
)


def describe_evaluation_metrics() -> None:

    def context_exact_sequence() -> None:

        def it_requires_lexical_identity() -> None:
            assert sequence_exact_match(
                (
                    "CO-SYN",
                    "/",
                    "<",
                    "计",
                    ",",
                    "算",
                    ">",
                    "END",
                ),
                (
                    "CO-SYN",
                    "/",
                    "<",
                    "计",
                    ",",
                    "算",
                    ">",
                    "END",
                ),
            )

    def context_structural_accuracy() -> None:

        def it_accepts_different_leaves_with_the_same_structure() -> None:
            reference = (
                "CO-SYN",
                "/",
                "<",
                "计",
                ",",
                "算",
                ">",
                "END",
            )

            prediction = (
                "CO-SYN",
                "/",
                "<",
                "合",
                ",",
                "理",
                ">",
                "END",
            )

            assert structural_match(
                reference,
                prediction,
            )

        def it_rejects_a_different_operator() -> None:
            reference = (
                "CO-SYN",
                "/",
                "<",
                "计",
                ",",
                "算",
                ">",
                "END",
            )

            prediction = (
                "CO",
                "/",
                "<",
                "计",
                ",",
                "算",
                ">",
                "END",
            )

            assert not structural_match(
                reference,
                prediction,
            )

    def context_structural_validity() -> None:

        def it_accepts_valid_structure() -> None:
            assert structurally_valid(
                (
                    "CO",
                    "/",
                    "<",
                    "中",
                    ",",
                    "国",
                    ">",
                    "END",
                )
            )

        def it_rejects_internal_end() -> None:
            assert not structurally_valid(
                (
                    "CO",
                    "/",
                    "<",
                    "中",
                    "END",
                    "国",
                    ">",
                    "END",
                )
            )

        def it_rejects_unbalanced_structure() -> None:
            assert not structurally_valid(
                (
                    "CO",
                    "/",
                    "<",
                    "中",
                    ",",
                    "国",
                    "END",
                )
            )


def describe_swpc_evaluation_metrics() -> None:
    from src.domain import DomainKind

    def context_structural_match() -> None:

        def it_compares_swpc_structure_without_leaf_identity() -> None:
            reference = (
                "TB",
                "/",
                "<",
                "Aa",
                ",",
                "Ab",
                ">",
                "END",
            )

            prediction = (
                "TB",
                "/",
                "<",
                "Ac",
                ",",
                "Ad",
                ">",
                "END",
            )

            assert structural_match(
                reference,
                prediction,
                domain=DomainKind.SWPC,
            )

    def context_structural_validity() -> None:

        def it_uses_the_swpc_parser() -> None:
            assert structurally_valid(
                (
                    "LR",
                    "/",
                    "<",
                    "Tp↓",
                    ",",
                    "Cc_4",
                    ">",
                    "END",
                ),
                domain=DomainKind.SWPC,
            )

            assert not structurally_valid(
                (
                    "LR",
                    "/",
                    "<",
                    "Aa",
                    ",",
                    "bad",
                    ">",
                    "END",
                ),
                domain=DomainKind.SWPC,
            )
