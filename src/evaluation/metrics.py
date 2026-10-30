"""Métricas estruturais dos domínios SWWC, SWPC e SWPC-SWWC."""

from collections.abc import Sequence

from src.domain import DomainKind
from src.encoding.tokens import (
    END_TOKEN,
    MODEL_SPECIAL_TOKENS,
)
from src.evaluation.signatures import (
    StructuralSignature,
    structural_signature,
)
from src.swwc.parser import (
    ParseError as SwwcParseError,
    parse as parse_swwc,
)
from src.swpc.parser import (
    ParseError as SwpcParseError,
    parse as parse_swpc,
)
from src.swpc_swwc.parser import (
    ParseError as CombinedParseError,
    parse as parse_combined,
)


class MetricError(ValueError):
    pass


def sequence_exact_match(
    reference: Sequence[str],
    prediction: Sequence[str],
) -> bool:
    return tuple(reference) == tuple(prediction)


def sequence_signature(
    tokens: Sequence[str],
    *,
    domain: DomainKind | str = DomainKind.SWWC,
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

    forbidden = set(MODEL_SPECIAL_TOKENS) - {END_TOKEN}

    invalid = set(tokens[:-1]) & forbidden

    if invalid:
        raise MetricError(
            "sequence contains model specials: "
            f"{sorted(invalid)!r}"
        )

    try:
        resolved_domain = DomainKind(domain)
    except (TypeError, ValueError) as error:
        raise MetricError(
            f"unsupported domain {domain!r}"
        ) from error

    try:
        if resolved_domain is DomainKind.SWWC:
            expression = parse_swwc(tokens[:-1])

        elif resolved_domain is DomainKind.SWPC:
            expression = parse_swpc(tokens[:-1])

        elif resolved_domain is DomainKind.SWPC_SWWC:
            expression = parse_combined(tokens[:-1])

        else:
            raise MetricError(
                f"unsupported domain {resolved_domain!r}"
            )

    except (
        SwwcParseError,
        SwpcParseError,
        CombinedParseError,
    ) as error:
        raise MetricError(str(error)) from error

    return structural_signature(expression)


def structural_match(
    reference: Sequence[str],
    prediction: Sequence[str],
    *,
    domain: DomainKind | str = DomainKind.SWWC,
) -> bool:
    try:
        reference_signature = sequence_signature(
            reference,
            domain=domain,
        )
    except MetricError as error:
        raise MetricError(
            "invalid reference sequence: "
            f"{error}"
        ) from error

    try:
        prediction_signature = sequence_signature(
            prediction,
            domain=domain,
        )
    except MetricError:
        return False

    return reference_signature == prediction_signature


def structurally_valid(
    tokens: Sequence[str],
    *,
    domain: DomainKind | str = DomainKind.SWWC,
) -> bool:
    try:
        sequence_signature(
            tokens,
            domain=domain,
        )
    except MetricError:
        return False

    return True
