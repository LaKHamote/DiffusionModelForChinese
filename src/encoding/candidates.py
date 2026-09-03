from src.encoding.vocabulary import ModelVocabulary


def clean_candidate_ids(
    vocabulary: ModelVocabulary,
) -> tuple[int, ...]:
    candidate_ids = {
        vocabulary.end_id,
        *vocabulary.operator_ids,
        *vocabulary.direction_ids,
        *vocabulary.delimiter_ids,
        *vocabulary.morpheme_ids,
    }

    return tuple(sorted(candidate_ids))
