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
            assert result.operators == ("MH",)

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
            assert result.operators == ("VC",)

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


def describe_swpc_structure_analysis() -> None:
    from src.domain import DomainKind

    def context_valid_expression() -> None:

        def it_accepts_a_directional_binary_layout() -> None:
            result = analyze_structure(
                (
                    "TB",
                    "/",
                    "<",
                    "Pf",
                    ",",
                    "Ok",
                    ">",
                    "END",
                ),
                domain=DomainKind.SWPC,
            )

            assert (
                result.supported_valid
            )

            assert (
                result.canonical_valid
            )

            assert (
                result.operators
                == (
                    "TB",
                )
            )

        def it_accepts_atomic_swpc_leaf_types() -> None:
            result = analyze_structure(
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

            assert (
                result.supported_valid
            )

            assert (
                result.operators
                == (
                    "LR",
                )
            )

    def context_recursive_expression() -> None:

        def it_collects_every_layout_node() -> None:
            result = analyze_structure(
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
                    "END",
                ),
                domain=DomainKind.SWPC,
            )

            assert (
                result.supported_valid
            )

            assert (
                result.operators
                == (
                    "TB",
                    "LR",
                )
            )

    def context_invalid_expression() -> None:

        def it_rejects_a_malformed_leaf() -> None:
            result = analyze_structure(
                (
                    "LR",
                    "/",
                    "<",
                    "Ee",
                    ",",
                    "p",
                    ">",
                    "END",
                ),
                domain=DomainKind.SWPC,
            )

            assert not (
                result.supported_valid
            )

            assert not (
                result.canonical_valid
            )

            assert (
                result.operators
                == ()
            )

        def it_rejects_missing_end() -> None:
            result = analyze_structure(
                (
                    "Gl",
                ),
                domain=DomainKind.SWPC,
            )

            assert not (
                result.supported_valid
            )

        def it_rejects_model_specials_inside_structure() -> None:
            result = analyze_structure(
                (
                    "LR",
                    "/",
                    "<",
                    "MASK",
                    ",",
                    "Aa",
                    ">",
                    "END",
                ),
                domain=DomainKind.SWPC,
            )

            assert not (
                result.supported_valid
            )


def describe_swpc_structure_analysis() -> None:
    from src.domain import DomainKind

    def context_valid_expression() -> None:

        def it_accepts_a_directional_binary_layout() -> None:
            result = analyze_structure(
                (
                    "TB",
                    "/",
                    "<",
                    "Pf",
                    ",",
                    "Ok",
                    ">",
                    "END",
                ),
                domain=DomainKind.SWPC,
            )

            assert (
                result.supported_valid
            )

            assert (
                result.canonical_valid
            )

            assert (
                result.operators
                == (
                    "TB",
                )
            )

        def it_accepts_atomic_swpc_leaf_types() -> None:
            result = analyze_structure(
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

            assert (
                result.supported_valid
            )

            assert (
                result.operators
                == (
                    "LR",
                )
            )

    def context_recursive_expression() -> None:

        def it_collects_every_layout_node() -> None:
            result = analyze_structure(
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
                    "END",
                ),
                domain=DomainKind.SWPC,
            )

            assert (
                result.supported_valid
            )

            assert (
                result.operators
                == (
                    "TB",
                    "LR",
                )
            )

    def context_invalid_expression() -> None:

        def it_rejects_a_malformed_leaf() -> None:
            result = analyze_structure(
                (
                    "LR",
                    "/",
                    "<",
                    "Ee",
                    ",",
                    "p",
                    ">",
                    "END",
                ),
                domain=DomainKind.SWPC,
            )

            assert not (
                result.supported_valid
            )

            assert not (
                result.canonical_valid
            )

            assert (
                result.operators
                == ()
            )

        def it_rejects_missing_end() -> None:
            result = analyze_structure(
                (
                    "Gl",
                ),
                domain=DomainKind.SWPC,
            )

            assert not (
                result.supported_valid
            )

        def it_rejects_model_specials_inside_structure() -> None:
            result = analyze_structure(
                (
                    "LR",
                    "/",
                    "<",
                    "MASK",
                    ",",
                    "Aa",
                    ">",
                    "END",
                ),
                domain=DomainKind.SWPC,
            )

            assert not (
                result.supported_valid
            )
