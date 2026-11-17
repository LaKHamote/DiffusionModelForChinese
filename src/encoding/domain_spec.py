"""Especificações de vocabulário dos domínios estruturais."""

from dataclasses import dataclass

from src.domain import DomainKind

from src.swwc.symbols import (
    DELIMITERS as SWWC_DELIMITERS,
    DIRECTION_MARKERS as SWWC_DIRECTION_MARKERS,
    SUPPORTED_OPERATORS as SWWC_SUPPORTED_OPERATORS,
    SWWC_RESERVED_SYMBOLS,
)

from src.swpc.symbols import (
    DELIMITERS as SWPC_DELIMITERS,
    DIRECTION_MARKERS as SWPC_DIRECTION_MARKERS,
    STRUCTURAL_LAYOUTS as SWPC_STRUCTURAL_LAYOUTS,
    SWPC_RESERVED_SYMBOLS,
)

from src.swpc_swwc.symbols import MSEQ_OPERATOR


@dataclass(frozen=True)
class VocabularySpec:
    supported_operators: tuple[str, ...]
    direction_markers: tuple[str, ...]
    delimiters: tuple[str, ...]
    forbidden_content_tokens: tuple[str, ...]

    def __post_init__(self) -> None:
        for name, values in (
            ("supported_operators", self.supported_operators),
            ("direction_markers", self.direction_markers),
            ("delimiters", self.delimiters),
            ("forbidden_content_tokens", self.forbidden_content_tokens),
        ):
            if len(values) != len(set(values)):
                raise ValueError(
                    f"{name} contains duplicates"
                )


def _unique(*groups: tuple[str, ...]) -> tuple[str, ...]:
    """Combina grupos preservando a ordem e removendo duplicatas."""
    return tuple(dict.fromkeys(
        value
        for group in groups
        for value in group
    ))


SWWC_VOCABULARY_SPEC = VocabularySpec(
    supported_operators=SWWC_SUPPORTED_OPERATORS,
    direction_markers=SWWC_DIRECTION_MARKERS,
    delimiters=SWWC_DELIMITERS,
    forbidden_content_tokens=SWWC_RESERVED_SYMBOLS,
)


SWPC_VOCABULARY_SPEC = VocabularySpec(
    supported_operators=SWPC_STRUCTURAL_LAYOUTS,
    direction_markers=SWPC_DIRECTION_MARKERS,
    delimiters=SWPC_DELIMITERS,
    forbidden_content_tokens=SWPC_RESERVED_SYMBOLS,
)


SWPC_SWWC_VOCABULARY_SPEC = VocabularySpec(
    supported_operators=_unique(
        SWWC_SUPPORTED_OPERATORS,
        SWPC_STRUCTURAL_LAYOUTS,
        (MSEQ_OPERATOR,),
    ),
    direction_markers=_unique(
        SWWC_DIRECTION_MARKERS,
        SWPC_DIRECTION_MARKERS,
    ),
    delimiters=_unique(
        SWWC_DELIMITERS,
        SWPC_DELIMITERS,
    ),
    forbidden_content_tokens=_unique(
        SWWC_RESERVED_SYMBOLS,
        SWPC_RESERVED_SYMBOLS,
        (MSEQ_OPERATOR,),
    ),
)


VOCABULARY_SPECS = {
    DomainKind.SWWC: SWWC_VOCABULARY_SPEC,
    DomainKind.SWPC: SWPC_VOCABULARY_SPEC,
    DomainKind.SWPC_SWWC: SWPC_SWWC_VOCABULARY_SPEC,
}


def vocabulary_spec_for(
    domain: DomainKind,
) -> VocabularySpec:
    return VOCABULARY_SPECS[domain]
