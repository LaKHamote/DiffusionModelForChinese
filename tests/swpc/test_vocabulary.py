from pathlib import Path

import pytest

from src.domain import DomainKind
from src.swpc.primitives import (
    load_primitive_matrix,
)
from src.swpc.vocabulary import (
    SwpcVocabularyError,
    build_swpc_content_inventory,
    build_swpc_vocabulary,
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


def _matrix():
    return load_primitive_matrix(
        MATRIX_PATH
    )


def describe_swpc_vocabulary() -> None:

    def context_content_inventory() -> None:

        def it_always_contains_all_676_primitives() -> None:
            inventory = (
                build_swpc_content_inventory(
                    (),
                    primitive_matrix=_matrix(),
                )
            )

            assert len(
                inventory.primitive_codes
            ) == 676

            assert (
                inventory.primitive_codes[0]
                == "Aa"
            )

            assert (
                inventory.primitive_codes[-1]
                == "Zz"
            )

        def it_adds_only_observed_simplified_variants() -> None:
            inventory = (
                build_swpc_content_inventory(
                    (
                        (
                            "LR",
                            "/",
                            "<",
                            "Tp↓",
                            ",",
                            "Cg↑",
                            ">",
                            "END",
                        ),
                    ),
                    primitive_matrix=_matrix(),
                )
            )

            assert (
                inventory.simplified_variants
                == (
                    "Cg↑",
                    "Tp↓",
                )
            )

            assert (
                "Aa↑"
                not in inventory.tokens
            )

        def it_adds_only_observed_macro_references() -> None:
            inventory = (
                build_swpc_content_inventory(
                    (
                        (
                            "LR",
                            "/",
                            "<",
                            "Cc_4",
                            ",",
                            "Aa",
                            ">",
                            "END",
                        ),
                    ),
                    primitive_matrix=_matrix(),
                )
            )

            assert (
                inventory.macro_references
                == (
                    "Cc_4",
                )
            )

            assert (
                "Cc_3"
                not in inventory.tokens
            )

        def it_keeps_inventory_categories_disjoint() -> None:
            inventory = (
                build_swpc_content_inventory(
                    (
                        (
                            "Tp↓",
                            "END",
                        ),
                        (
                            "Cc_4",
                            "END",
                        ),
                    ),
                    primitive_matrix=_matrix(),
                )
            )

            assert not (
                set(
                    inventory.primitive_codes
                )
                & set(
                    inventory.simplified_variants
                )
            )

            assert not (
                set(
                    inventory.primitive_codes
                )
                & set(
                    inventory.macro_references
                )
            )

        def it_rejects_malformed_content() -> None:
            with pytest.raises(
                SwpcVocabularyError,
                match="unexpected SWPC content token",
            ):
                build_swpc_content_inventory(
                    (
                        (
                            "LR",
                            "/",
                            "<",
                            "Aa",
                            ",",
                            "p",
                            ">",
                            "END",
                        ),
                    ),
                    primitive_matrix=_matrix(),
                )

    def context_model_vocabulary() -> None:

        def it_builds_a_swpc_model_vocabulary() -> None:
            vocabulary = (
                build_swpc_vocabulary(
                    (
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
                    ),
                    primitive_matrix=_matrix(),
                )
            )

            assert (
                vocabulary.domain
                is DomainKind.SWPC
            )

            assert (
                len(
                    vocabulary.content_tokens
                )
                == 678
            )

            assert (
                "Aa"
                in vocabulary
            )

            assert (
                "Zz"
                in vocabulary
            )

            assert (
                "Tp↓"
                in vocabulary
            )

            assert (
                "Cc_4"
                in vocabulary
            )
