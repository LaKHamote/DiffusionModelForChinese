import pytest

from src.domain import DomainKind
from src.encoding.vocabulary import (
    ModelVocabulary,
    VocabularyError,
)
from src.swwc.symbols import (
    SUPPORTED_OPERATORS,
)
from src.swpc.symbols import (
    DELIMITERS,
    DIRECTION_MARKERS,
    STRUCTURAL_LAYOUTS,
)


def describe_domain_aware_vocabulary() -> None:

    def context_domain_kind() -> None:

        def it_exposes_swwc_and_swpc() -> None:
            assert (
                DomainKind.SWWC.value
                == "swwc"
            )

            assert (
                DomainKind.SWPC.value
                == "swpc"
            )

    def context_default_domain() -> None:

        def it_remains_swwc_for_backward_compatibility() -> None:
            vocabulary = (
                ModelVocabulary()
            )

            assert (
                vocabulary.domain
                is DomainKind.SWWC
            )

            assert (
                vocabulary.operators
                == SUPPORTED_OPERATORS
            )

    def context_generic_content_api() -> None:

        def it_keeps_morpheme_aliases() -> None:
            vocabulary = ModelVocabulary(
                content_tokens=(
                    "计",
                    "算",
                )
            )

            assert (
                vocabulary.content_tokens
                == (
                    "计",
                    "算",
                )
            )

            assert (
                vocabulary.morphemes
                == vocabulary.content_tokens
            )

            assert (
                vocabulary.morpheme_ids
                == vocabulary.content_ids
            )

        def it_rejects_both_content_names_at_once() -> None:
            with pytest.raises(
                VocabularyError,
                match="either morphemes or content_tokens",
            ):
                ModelVocabulary(
                    morphemes=(
                        "计",
                    ),
                    content_tokens=(
                        "算",
                    ),
                )

    def context_swpc_domain() -> None:

        def it_uses_swpc_structural_syntax() -> None:
            vocabulary = ModelVocabulary(
                domain=DomainKind.SWPC,
                content_tokens=(
                    "Aa",
                    "Tp↓",
                    "Cc_4",
                ),
            )

            assert (
                vocabulary.operators
                == STRUCTURAL_LAYOUTS
            )

            assert (
                vocabulary.direction_markers
                == DIRECTION_MARKERS
            )

            assert (
                vocabulary.delimiters
                == DELIMITERS
            )

            assert (
                vocabulary.content_tokens
                == (
                    "Aa",
                    "Tp↓",
                    "Cc_4",
                )
            )

        def it_round_trips_swpc_tokens() -> None:
            vocabulary = ModelVocabulary(
                domain=DomainKind.SWPC,
                content_tokens=(
                    "Aa",
                    "Bb",
                ),
            )

            tokens = (
                "LR",
                "/",
                "<",
                "Aa",
                ",",
                "Bb",
                ">",
                "END",
            )

            assert (
                vocabulary.decode(
                    vocabulary.encode(
                        tokens
                    )
                )
                == tokens
            )

        def it_rejects_swwc_operator_in_swpc() -> None:
            with pytest.raises(
                VocabularyError,
                match="unsupported model operators",
            ):
                ModelVocabulary(
                    domain=DomainKind.SWPC,
                    operators=(
                        "CO",
                    ),
                )

        def it_rejects_swpc_syntax_as_content() -> None:
            with pytest.raises(
                VocabularyError,
                match="reserved token",
            ):
                ModelVocabulary(
                    domain=DomainKind.SWPC,
                    content_tokens=(
                        "LR",
                    ),
                )
