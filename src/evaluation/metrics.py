from collections.abc import Sequence

from src.encoding.tokens import (
    END_TOKEN,
    MODEL_SPECIAL_TOKENS,
)
from src.evaluation.signatures import (
    StructuralSignature,
    structural_signature,
)
from src.swwc.parser import ParseError, parse


class MetricError(ValueError):
    pass


def sequence_exact_match(
    reference: Sequence[str],
    prediction: Sequence[str],
) -> bool:
    return tuple(reference) == tuple(prediction)


def sequence_signature(
    tokens: Sequence[str],
) -> StructuralSignature:
    tokens = tuple(tokens)

    if not tokens:
        raise MetricError(
            "sequence cannot be empty"
        )

    if tokens[-1] != END_TOKEN:
        raise MetricError(
            "sequence must end with END"
        )

    if END_TOKEN in tokens[:-1]:
        raise MetricError(
            "END cannot appear inside the structure"
        )

    forbidden = (
        set(MODEL_SPECIAL_TOKENS)
        - {END_TOKEN}
    )

    invalid = (
        set(tokens[:-1])
        & forbidden
    )

    if invalid:
        raise MetricError(
            f"sequence contains model specials: "
            f"{sorted(invalid)!r}"
        )

    try:
        expression = parse(
            tokens[:-1]
        )
    except ParseError as error:
        raise MetricError(
            str(error)
        ) from error

    return structural_signature(
        expression
    )


def structural_match(
    reference: Sequence[str],
    prediction: Sequence[str],
) -> bool:
    try:
        reference_signature = sequence_signature(
            reference
        )
    except MetricError as error:
        raise MetricError(
            f"invalid reference sequence: {error}"
        ) from error

    try:
        prediction_signature = sequence_signature(
            prediction
        )
    except MetricError:
        return False

    return (
        reference_signature
        == prediction_signature
    )


def structurally_valid(
    tokens: Sequence[str],
) -> bool:
    try:
        sequence_signature(tokens)
    except MetricError:
        return False

    return True
