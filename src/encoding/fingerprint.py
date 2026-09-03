import hashlib
import json

from src.encoding.vocabulary import ModelVocabulary


def vocabulary_fingerprint(
    vocabulary: ModelVocabulary,
) -> str:
    payload = {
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

    serialized = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")

    return hashlib.sha256(
        serialized
    ).hexdigest()
