import pytest

from src.adapters.swwc_tree import (
    RawTreeError,
    from_dict,
)
from src.swwc.expression import Expression


def describe_swwc_tree_adapter() -> None:

    def context_leaf_nodes() -> None:

        def it_reads_plain_leaf() -> None:
            assert from_dict(
                {"v": "计算"}
            ) == Expression(
                "计算"
            )

        def it_converts_char_to_a_leaf() -> None:
            assert from_dict(
                {
                    "op": "Char",
                    "v": "计",
                }
            ) == Expression(
                "计"
            )

    def context_structural_nodes() -> None:

        def it_reads_binary_structure() -> None:
            expression = from_dict(
                {
                    "op": "CO-SYN",
                    "delim": "/",
                    "l": {"v": "计"},
                    "r": {"v": "算"},
                }
            )

            assert expression == Expression(
                "CO-SYN",
                children=(
                    Expression("计"),
                    Expression("算"),
                ),
                direction="/",
            )

        def it_requires_direction_by_default() -> None:
            with pytest.raises(RawTreeError):
                from_dict(
                    {
                        "op": "CO-SYN",
                        "l": {"v": "计"},
                        "r": {"v": "算"},
                    }
                )

        def it_can_use_an_explicit_default_direction() -> None:
            expression = from_dict(
                {
                    "op": "CO-SYN",
                    "l": {"v": "计"},
                    "r": {"v": "算"},
                },
                default_direction="/",
            )

            assert expression.direction == "/"

    def context_legacy_normalization() -> None:

        def it_rejects_operator_typo_in_strict_mode() -> None:
            with pytest.raises(RawTreeError):
                from_dict(
                    {
                        "op": "CO--SYN",
                        "delim": "/",
                        "l": {"v": "计"},
                        "r": {"v": "算"},
                    }
                )

        def it_normalizes_known_typo_in_compatibility_mode() -> None:
            expression = from_dict(
                {
                    "op": "CO--SYN",
                    "delim": "/",
                    "l": {"v": "计"},
                    "r": {"v": "算"},
                },
                compatibility_mode=True,
            )

            assert expression.symbol == "CO-SYN"

        def it_requires_compatibility_mode_for_degenerate_wrapper() -> None:
            raw = {
                "op": "MH",
                "delim": "/",
                "arg": {"v": "忙"},
            }

            with pytest.raises(RawTreeError):
                from_dict(raw)

            assert from_dict(
                raw,
                compatibility_mode=True,
            ) == Expression(
                "忙"
            )

    def context_invalid_raw_data() -> None:

        def it_rejects_unknown_operator() -> None:
            with pytest.raises(RawTreeError):
                from_dict(
                    {
                        "op": "UNKNOWN",
                        "delim": "/",
                        "l": {"v": "甲"},
                        "r": {"v": "乙"},
                    }
                )
