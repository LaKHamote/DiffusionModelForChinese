from pathlib import Path

from src.data.records import GoldExample
from src.data.vocabulary import (
    build_domain_vocabulary,
)
from src.domain import DomainKind
from src.encoding.sequence import (
    ModelSequence,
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


def describe_domain_vocabulary_builder() -> None:

    def context_swwc() -> None:

        def it_builds_the_existing_morpheme_inventory() -> None:
            example = GoldExample(
                word="example",
                freq=1.0,
                sequence=ModelSequence(
                    tokens=(
                        "CO",
                        "/",
                        "<",
                        "a",
                        ",",
                        "b",
                        ">",
                        "END",
                    ),
                    depths=(
                        0,
                        0,
                        0,
                        1,
                        0,
                        1,
                        0,
                        0,
                    ),
                ),
            )

            vocabulary = (
                build_domain_vocabulary(
                    (
                        example,
                    ),
                    domain=DomainKind.SWWC,
                )
            )

            assert (
                vocabulary.domain
                is DomainKind.SWWC
            )

            assert (
                vocabulary.content_tokens
                == (
                    "a",
                    "b",
                )
            )

    def context_swpc() -> None:

        def it_combines_the_matrix_with_observed_special_leaves() -> None:
            example = GoldExample(
                word="example",
                freq=0.0,
                sequence=ModelSequence(
                    tokens=(
                        "LR",
                        "/",
                        "<",
                        "Tp↓",
                        ",",
                        "Cc_4",
                        ">",
                        "END",
                    ),
                    depths=(
                        0,
                        0,
                        0,
                        1,
                        0,
                        1,
                        0,
                        0,
                    ),
                ),
            )

            vocabulary = (
                build_domain_vocabulary(
                    (
                        example,
                    ),
                    domain=DomainKind.SWPC,
                    primitive_matrix_path=(
                        MATRIX_PATH
                    ),
                )
            )

            assert (
                vocabulary.domain
                is DomainKind.SWPC
            )

            assert len(
                vocabulary.content_tokens
            ) == 678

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

            assert (
                "Aa↑"
                not in vocabulary
            )
