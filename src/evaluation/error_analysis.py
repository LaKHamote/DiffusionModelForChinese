from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

from src.domain import DomainKind
from src.encoding.tokens import END_TOKEN
from src.encoding.vocabulary import (
    ModelVocabulary,
)
from src.swwc.symbols import (
    DELIMITERS,
    DIRECTION_MARKERS,
    RELIABILITY_TAGS,
    SUPPORTED_OPERATORS,
)


CATEGORY_ORDER = (
    "operator",
    "direction",
    "delimiter",
    "morpheme",
    "reliability",
    "END",
    "other",
)

SWPC_CATEGORY_ORDER = (
    "operator",
    "direction",
    "delimiter",
    "content",
    "END",
    "other",
)


class ErrorAnalysisError(ValueError):
    pass


@dataclass(frozen=True)
class ErrorCategoryCount:
    category: str
    token_errors: int
    affected_sequences: int


@dataclass(frozen=True)
class ReconstructionErrorBreakdown:
    total_token_errors: int
    non_exact_sequences: int
    categories: tuple[ErrorCategoryCount, ...]


def reconstruction_error_breakdown(
    references: Sequence[Sequence[str]],
    predictions: Sequence[Sequence[str]],
    *,
    morphemes: Sequence[str] | None = None,
    vocabulary: ModelVocabulary | None = None,
) -> ReconstructionErrorBreakdown:
    if (
        len(references)
        != len(predictions)
    ):
        raise ErrorAnalysisError(
            "references and predictions "
            "must have the same length"
        )

    if (
        morphemes is not None
        and vocabulary is not None
    ):
        raise ErrorAnalysisError(
            "provide either morphemes "
            "or vocabulary, not both"
        )

    if (
        morphemes is None
        and vocabulary is None
    ):
        raise ErrorAnalysisError(
            "morphemes or vocabulary is required"
        )

    morpheme_set = (
        frozenset(morphemes)
        if morphemes is not None
        else None
    )

    category_order = (
        SWPC_CATEGORY_ORDER
        if (
            vocabulary is not None
            and vocabulary.domain
            is DomainKind.SWPC
        )
        else CATEGORY_ORDER
    )

    token_counts: Counter[str] = Counter()
    sequence_counts: Counter[str] = Counter()

    total_token_errors = 0
    non_exact_sequences = 0

    for reference, prediction in zip(
        references,
        predictions,
        strict=True,
    ):
        reference = tuple(
            reference
        )

        prediction = tuple(
            prediction
        )

        if (
            len(reference)
            != len(prediction)
        ):
            raise ErrorAnalysisError(
                "paired sequences must have "
                "equal length"
            )

        affected = set()

        for gold, predicted in zip(
            reference,
            prediction,
            strict=True,
        ):
            if gold == predicted:
                continue

            category = classify_gold_token(
                gold,
                morphemes=morpheme_set,
                vocabulary=vocabulary,
            )

            token_counts[
                category
            ] += 1

            affected.add(
                category
            )

            total_token_errors += 1

        if affected:
            non_exact_sequences += 1

            for category in affected:
                sequence_counts[
                    category
                ] += 1

    return ReconstructionErrorBreakdown(
        total_token_errors=(
            total_token_errors
        ),
        non_exact_sequences=(
            non_exact_sequences
        ),
        categories=tuple(
            ErrorCategoryCount(
                category=category,
                token_errors=(
                    token_counts[
                        category
                    ]
                ),
                affected_sequences=(
                    sequence_counts[
                        category
                    ]
                ),
            )
            for category
            in category_order
        ),
    )


def classify_gold_token(
    token: str,
    *,
    morphemes: frozenset[str] | None = None,
    vocabulary: ModelVocabulary | None = None,
) -> str:
    if token == END_TOKEN:
        return "END"

    if vocabulary is not None:
        if token in vocabulary.operators:
            return "operator"

        if token in vocabulary.direction_markers:
            return "direction"

        if token in vocabulary.delimiters:
            return "delimiter"

        if (
            vocabulary.domain
            is DomainKind.SWWC
            and token
            in RELIABILITY_TAGS
        ):
            return "reliability"

        if token in vocabulary.content_tokens:
            if (
                vocabulary.domain
                is DomainKind.SWPC
            ):
                return "content"

            return "morpheme"

        return "other"

    if morphemes is None:
        raise ErrorAnalysisError(
            "morphemes or vocabulary is required"
        )

    if token in SUPPORTED_OPERATORS:
        return "operator"

    if token in DIRECTION_MARKERS:
        return "direction"

    if token in DELIMITERS:
        return "delimiter"

    if token in RELIABILITY_TAGS:
        return "reliability"

    if token in morphemes:
        return "morpheme"

    return "other"
