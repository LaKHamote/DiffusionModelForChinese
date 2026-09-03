from src.encoding.fingerprint import (
    vocabulary_fingerprint,
)
from src.encoding.vocabulary import ModelVocabulary
from src.swwc.symbols import CANONICAL_OPERATORS


def describe_vocabulary_fingerprint() -> None:

    def context_identical_vocabularies() -> None:

        def it_is_stable() -> None:
            first = ModelVocabulary(
                morphemes=(
                    "计",
                    "算",
                )
            )

            second = ModelVocabulary(
                morphemes=(
                    "计",
                    "算",
                )
            )

            assert (
                vocabulary_fingerprint(first)
                == vocabulary_fingerprint(second)
            )

    def context_token_order() -> None:

        def it_changes_when_morpheme_order_changes() -> None:
            first = ModelVocabulary(
                morphemes=(
                    "计",
                    "算",
                )
            )

            second = ModelVocabulary(
                morphemes=(
                    "算",
                    "计",
                )
            )

            assert (
                vocabulary_fingerprint(first)
                != vocabulary_fingerprint(second)
            )

    def context_operator_space() -> None:

        def it_changes_when_model_operators_change() -> None:
            first = ModelVocabulary(
                morphemes=("计",)
            )

            second = ModelVocabulary(
                morphemes=("计",),
                operators=CANONICAL_OPERATORS,
            )

            assert (
                vocabulary_fingerprint(first)
                != vocabulary_fingerprint(second)
            )
