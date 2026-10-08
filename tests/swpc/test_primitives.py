from pathlib import Path

import pytest

from src.swpc.primitives import (
    PrimitiveMatrixError,
    is_macro_reference,
    is_primitive_code,
    is_simplified_variant,
    load_primitive_matrix,
    macro_reference_base,
    macro_reference_count,
    simplified_variant_base,
)


ROOT = Path(
    __file__
).resolve().parents[2]

MATRIX_PATH = (
    ROOT
    / "data"
    / "swpc"
    / "primitive_matrix.csv"
)


def describe_swpc_primitives() -> None:

    def context_l1_codes() -> None:

        def it_accepts_the_26_by_26_coordinate_space() -> None:
            assert is_primitive_code(
                "Aa"
            )

            assert is_primitive_code(
                "Gg"
            )

            assert is_primitive_code(
                "Jl"
            )

            assert is_primitive_code(
                "Kn"
            )

            assert is_primitive_code(
                "Zm"
            )

            assert is_primitive_code(
                "Zz"
            )

        @pytest.mark.parametrize(
            "token",
            (
                "",
                "A",
                "aa",
                "AA",
                "GZ",
                "Tp↓",
                "Cc_4",
            ),
        )
        def it_rejects_non_l1_codes(
            token: str,
        ) -> None:
            assert not is_primitive_code(
                token
            )

    def context_simplified_variants() -> None:

        def it_treats_variants_as_atomic_leaf_tokens() -> None:
            assert is_simplified_variant(
                "Tp↓"
            )

            assert is_simplified_variant(
                "Cg↑"
            )

            assert is_simplified_variant(
                "Ql↑"
            )

        def it_recovers_the_underlying_l1_code() -> None:
            assert (
                simplified_variant_base(
                    "Tp↓"
                )
                == "Tp"
            )

            assert (
                simplified_variant_base(
                    "Cg↑"
                )
                == "Cg"
            )

        @pytest.mark.parametrize(
            "token",
            (
                "Tp",
                "Tp*",
                "Tp#",
                "T↓",
                "tp↓",
                "GZ↑",
            ),
        )
        def it_rejects_invalid_variant_forms(
            token: str,
        ) -> None:
            assert not is_simplified_variant(
                token
            )

    def context_macro_references() -> None:

        def it_accepts_a_single_digit_macro_count() -> None:
            assert is_macro_reference(
                "Cc_1"
            )

            assert is_macro_reference(
                "Cc_4"
            )

            assert is_macro_reference(
                "Kf_9"
            )

        def it_recovers_the_underlying_l1_code() -> None:
            assert (
                macro_reference_base(
                    "Cc_4"
                )
                == "Cc"
            )

        def it_recovers_the_macro_count() -> None:
            assert (
                macro_reference_count(
                    "Cc_4"
                )
                == 4
            )

            assert (
                macro_reference_count(
                    "Kf_9"
                )
                == 9
            )

        @pytest.mark.parametrize(
            "token",
            (
                "Cc",
                "Cc_",
                "Cc_0",
                "Cc_10",
                "Cc_27",
                "X_3",
                "cc_4",
            ),
        )
        def it_rejects_invalid_macro_references(
            token: str,
        ) -> None:
            assert not is_macro_reference(
                token
            )

        def it_returns_none_for_invalid_macro_parts() -> None:
            assert (
                macro_reference_base(
                    "Cc_10"
                )
                is None
            )

            assert (
                macro_reference_count(
                    "Cc_10"
                )
                is None
            )

    def context_canonical_matrix() -> None:

        def it_loads_all_676_coordinates() -> None:
            matrix = load_primitive_matrix(
                MATRIX_PATH
            )

            assert len(
                matrix
            ) == 676

            assert len(
                set(
                    matrix.codes
                )
            ) == 676

        def it_preserves_non_hanzi_primitive_glyphs() -> None:
            matrix = load_primitive_matrix(
                MATRIX_PATH
            )

            assert (
                matrix.primitive_for(
                    "Jl"
                )
                == "〢"
            )

            assert (
                matrix.primitive_for(
                    "Kn"
                )
                == "ㄐ"
            )

        def it_preserves_reviewed_matrix_entries_without_reinterpreting_them() -> None:
            matrix = load_primitive_matrix(
                MATRIX_PATH
            )

            assert (
                matrix.primitive_for(
                    "Ox"
                )
                == "夊"
            )

            assert (
                matrix.primitive_for(
                    "Zm"
                )
                == "卖"
            )

        def it_allows_the_same_glyph_at_multiple_coordinates() -> None:
            matrix = load_primitive_matrix(
                MATRIX_PATH
            )

            assert (
                matrix.codes_for(
                    "世"
                )
                == (
                    "An",
                    "Zx",
                )
            )

        def it_maps_cc_to_the_repeated_primitive_once() -> None:
            matrix = load_primitive_matrix(
                MATRIX_PATH
            )

            assert (
                matrix.primitive_for(
                    "Cc"
                )
                == "又"
            )

    def context_invalid_matrix() -> None:

        def it_rejects_a_matrix_that_does_not_cover_26_by_26(
            tmp_path: Path,
        ) -> None:
            path = (
                tmp_path
                / "matrix.csv"
            )

            path.write_text(
                "code,matrix_row,"
                "matrix_column,"
                "primitive\n"
                "Aa,A,a,工\n",
                encoding="utf-8",
            )

            with pytest.raises(
                PrimitiveMatrixError,
                match=(
                    "exactly 676 entries"
                ),
            ):
                load_primitive_matrix(
                    path
                )
