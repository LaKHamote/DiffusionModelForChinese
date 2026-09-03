import pytest

from src.encoding.tokens import MODEL_SPECIAL_TOKENS
from src.encoding.vocabulary import (
    ModelVocabulary,
    VocabularyError,
)
from src.swwc.symbols import (
    CANONICAL_OPERATORS,
    PRA_OPERATOR,
    SUPPORTED_OPERATORS,
    UNVERIFIED_TAG,
    VC_OPERATOR,
)


def describe_model_vocabulary() -> None:

    def context_default_operator_space() -> None:

        def it_uses_all_supported_gold_operators() -> None:
            vocabulary = ModelVocabulary()

            assert vocabulary.operators == SUPPORTED_OPERATORS
            assert VC_OPERATOR in vocabulary
            assert PRA_OPERATOR in vocabulary

        def it_does_not_include_reliability_tags() -> None:
            vocabulary = ModelVocabulary()

            assert UNVERIFIED_TAG not in vocabulary

    def context_custom_operator_space() -> None:

        def it_can_use_only_canonical_operators() -> None:
            vocabulary = ModelVocabulary(
                operators=CANONICAL_OPERATORS,
            )

            assert VC_OPERATOR not in vocabulary
            assert PRA_OPERATOR not in vocabulary

        def it_rejects_unknown_operators() -> None:
            with pytest.raises(VocabularyError):
                ModelVocabulary(
                    operators=("NOT-AN-OPERATOR",),
                )

    def context_morphemes() -> None:

        def it_preserves_composite_morphemes() -> None:
            vocabulary = ModelVocabulary(
                morphemes=(
                    "计",
                    "计算",
                    "机",
                )
            )

            assert vocabulary.morphemes == (
                "计",
                "计算",
                "机",
            )

        def it_rejects_reserved_symbols() -> None:
            with pytest.raises(VocabularyError):
                ModelVocabulary(
                    morphemes=(
                        UNVERIFIED_TAG,
                    )
                )

    def context_token_ids() -> None:

        def it_places_model_specials_first() -> None:
            vocabulary = ModelVocabulary(
                morphemes=("计",)
            )

            assert (
                vocabulary.tokens[
                    :len(MODEL_SPECIAL_TOKENS)
                ]
                == MODEL_SPECIAL_TOKENS
            )

        def it_round_trips_tokens_and_ids() -> None:
            vocabulary = ModelVocabulary(
                morphemes=(
                    "计",
                    "算",
                )
            )

            tokens = (
                "CO-SYN",
                "/",
                "<",
                "计",
                ",",
                "算",
                ">",
                "END",
            )

            assert vocabulary.decode(
                vocabulary.encode(tokens)
            ) == tokens

    def context_unknown_tokens() -> None:

        def it_raises_in_strict_mode() -> None:
            vocabulary = ModelVocabulary(
                morphemes=("计",)
            )

            with pytest.raises(VocabularyError):
                vocabulary.encode(
                    ("未知",),
                )

        def it_maps_to_unk_when_not_strict() -> None:
            vocabulary = ModelVocabulary(
                morphemes=("计",)
            )

            assert vocabulary.encode(
                ("未知",),
                strict=False,
            ) == (
                vocabulary.unk_id,
            )
