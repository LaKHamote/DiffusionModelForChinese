from src.swwc.symbols import (
    ANNOTATION_SYMBOLS,
    ANNOTATION_WRAPPERS,
    CANONICAL_OPERATORS,
    DELIMITERS,
    DIRECTION_MARKERS,
    LEGACY_OPERATORS,
    PRA_OPERATOR,
    RELIABILITY_TAGS,
    SUPPORTED_OPERATORS,
    SWWC_RESERVED_SYMBOLS,
    VC_OPERATOR,
)


def describe_swwc_symbols() -> None:

    def context_operator_classification() -> None:

        def it_has_29_canonical_operators() -> None:
            assert len(CANONICAL_OPERATORS) == 29

        def it_classifies_vc_as_legacy() -> None:
            assert LEGACY_OPERATORS == (
                VC_OPERATOR,
            )

        def it_classifies_pra_as_an_annotation_wrapper() -> None:
            assert ANNOTATION_WRAPPERS == (
                PRA_OPERATOR,
            )

        def it_supports_the_gold_legacy_space() -> None:
            assert SUPPORTED_OPERATORS == (
                CANONICAL_OPERATORS
                + LEGACY_OPERATORS
                + ANNOTATION_WRAPPERS
            )
            assert len(SUPPORTED_OPERATORS) == 31

    def context_annotation_symbols() -> None:

        def it_keeps_reliability_tags_separate() -> None:
            assert ANNOTATION_SYMBOLS == RELIABILITY_TAGS

        def it_reserves_annotation_symbols() -> None:
            assert set(RELIABILITY_TAGS).issubset(
                SWWC_RESERVED_SYMBOLS
            )

    def context_reserved_symbols() -> None:

        def it_contains_no_duplicates() -> None:
            assert len(SWWC_RESERVED_SYMBOLS) == len(
                set(SWWC_RESERVED_SYMBOLS)
            )

        def it_contains_syntax_categories() -> None:
            assert set(SUPPORTED_OPERATORS).issubset(
                SWWC_RESERVED_SYMBOLS
            )
            assert set(DIRECTION_MARKERS).issubset(
                SWWC_RESERVED_SYMBOLS
            )
            assert set(DELIMITERS).issubset(
                SWWC_RESERVED_SYMBOLS
            )
