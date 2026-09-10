from src.evaluation.structure_analysis import (
    analyze_structure,
)


def describe_structure_analysis() -> None:

    def context_canonical_expression() -> None:

        def it_is_supported_and_canonical() -> None:
            result = analyze_structure(
                (
                    "MH",
                    "/",
                    "<",
                    "中",
                    ",",
                    "国",
                    ">",
                    "END",
                )
            )

            assert result.supported_valid
            assert result.canonical_valid
            assert result.operators == (
                "MH",
            )

    def context_legacy_expression() -> None:

        def it_is_supported_but_not_canonical() -> None:
            result = analyze_structure(
                (
                    "VC",
                    "/",
                    "<",
                    "音",
                    ",",
                    "破",
                    ">",
                    "END",
                )
            )

            assert result.supported_valid
            assert not result.canonical_valid
            assert result.operators == (
                "VC",
            )

    def context_nested_expression() -> None:

        def it_collects_every_operator_node() -> None:
            result = analyze_structure(
                (
                    "LEX",
                    "[",
                    "SUF",
                    "/",
                    "<",
                    "善",
                    ",",
                    "于",
                    ">",
                    "]",
                    "END",
                )
            )

            assert result.supported_valid
            assert result.canonical_valid
            assert result.operators == (
                "LEX",
                "SUF",
            )

    def context_invalid_expression() -> None:

        def it_is_neither_supported_nor_canonical() -> None:
            result = analyze_structure(
                (
                    "MH",
                    "/",
                    "<",
                    "中",
                    ",",
                    "END",
                )
            )

            assert not result.supported_valid
            assert not result.canonical_valid
            assert result.operators == ()
