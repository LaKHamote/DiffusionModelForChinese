import hashlib
import json

from src.domain import DomainKind
from src.encoding.vocabulary import ModelVocabulary


def vocabulary_fingerprint(
    vocabulary: ModelVocabulary,
) -> str:
    if vocabulary.domain is DomainKind.SWWC:
        payload = _legacy_swwc_payload(
            vocabulary
        )
    else:
        payload = _domain_aware_payload(
            vocabulary
        )

    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    return hashlib.sha256(
        serialized
    ).hexdigest()


def _legacy_swwc_payload(
    vocabulary: ModelVocabulary,
) -> dict:
    """
    Preserve the exact fingerprint format used by
    existing SWWC checkpoints.
    """
    return {
        "version": 1,
        "operators": list(
            vocabulary.operators
        ),
        "morphemes": list(
            vocabulary.morphemes
        ),
        "tokens": list(
            vocabulary.tokens
        ),
    }


def _domain_aware_payload(
    vocabulary: ModelVocabulary,
) -> dict:
    return {
        "version": 2,
        "domain": vocabulary.domain.value,
        "operators": list(
            vocabulary.operators
        ),
        "direction_markers": list(
            vocabulary.direction_markers
        ),
        "delimiters": list(
            vocabulary.delimiters
        ),
        "content_tokens": list(
            vocabulary.content_tokens
        ),
        "tokens": list(
            vocabulary.tokens
        ),
    }
