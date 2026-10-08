from src.swpc.symbols import (
    BINARY_LAYOUTS,
    DELIMITERS,
    DIRECTION_MARKERS,
    LAYOUT_LABELS,
    SG_LAYOUT,
    STRUCTURAL_LAYOUTS,
    SWPC_RESERVED_SYMBOLS,
    TERNARY_LAYOUTS,
    VARIADIC_LAYOUTS,
)


def describe_swpc_symbols() -> None:

    def context_layout_inventory() -> None:

        def it_has_thirteen_swpc_layout_categories() -> None:
            assert len(LAYOUT_LABELS) == 13

        def it_keeps_sg_as_a_non_serialized_layout_label() -> None:
            assert SG_LAYOUT == "SG"
            assert SG_LAYOUT not in STRUCTURAL_LAYOUTS
            assert SG_LAYOUT not in SWPC_RESERVED_SYMBOLS

        def it_classifies_fixed_and_variable_arities() -> None:
            assert set(BINARY_LAYOUTS) == {
                "LR",
                "TB",
                "EF",
                "ET",
                "EB",
                "EL",
                "DT",
                "DB",
                "DL",
            }

            assert set(TERNARY_LAYOUTS) == {
                "LMR",
                "TMB",
            }

            assert VARIADIC_LAYOUTS == ("HC",)

        def it_has_twelve_serialized_structural_layouts() -> None:
            assert len(STRUCTURAL_LAYOUTS) == 12

    def context_direction_markers() -> None:

        def it_uses_the_observed_swpc_direction_tokens() -> None:
            assert DIRECTION_MARKERS == (
                "/",
                "‡",
            )

    def context_delimiters() -> None:

        def it_uses_angle_brackets_and_commas() -> None:
            assert DELIMITERS == (
                "<",
                ">",
                ",",
            )

    def context_reserved_symbols() -> None:

        def it_contains_structural_syntax() -> None:
            assert set(STRUCTURAL_LAYOUTS).issubset(SWPC_RESERVED_SYMBOLS)
            assert set(DIRECTION_MARKERS).issubset(SWPC_RESERVED_SYMBOLS)
            assert set(DELIMITERS).issubset(SWPC_RESERVED_SYMBOLS)

        def it_contains_no_duplicates() -> None:
            assert len(SWPC_RESERVED_SYMBOLS) == len(set(SWPC_RESERVED_SYMBOLS))
