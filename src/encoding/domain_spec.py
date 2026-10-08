from dataclasses import dataclass

from src.domain import DomainKind
from src.swwc.symbols import (
    DELIMITERS as SWWC_DELIMITERS,
)
from src.swwc.symbols import (
    DIRECTION_MARKERS as SWWC_DIRECTION_MARKERS,
)
from src.swwc.symbols import (
    SUPPORTED_OPERATORS as SWWC_SUPPORTED_OPERATORS,
)
from src.swwc.symbols import (
    SWWC_RESERVED_SYMBOLS,
)
from src.swpc.symbols import (
    DELIMITERS as SWPC_DELIMITERS,
)
from src.swpc.symbols import (
    DIRECTION_MARKERS as SWPC_DIRECTION_MARKERS,
)
from src.swpc.symbols import (
    STRUCTURAL_LAYOUTS as SWPC_STRUCTURAL_LAYOUTS,
)
from src.swpc.symbols import (
    SWPC_RESERVED_SYMBOLS,
)


@dataclass(frozen=True)
class VocabularySpec:
    supported_operators: tuple[str, ...]
    direction_markers: tuple[str, ...]
    delimiters: tuple[str, ...]
    forbidden_content_tokens: tuple[str, ...]

    def __post_init__(self) -> None:
        for name, values in (
            (
                "supported_operators",
                self.supported_operators,
            ),
            (
                "direction_markers",
                self.direction_markers,
            ),
            (
                "delimiters",
                self.delimiters,
            ),
            (
                "forbidden_content_tokens",
                self.forbidden_content_tokens,
            ),
        ):
            if len(values) != len(set(values)):
                raise ValueError(
                    f"{name} contains duplicates"
                )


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


VOCABULARY_SPECS = {
    DomainKind.SWWC: SWWC_VOCABULARY_SPEC,
    DomainKind.SWPC: SWPC_VOCABULARY_SPEC,
}


def vocabulary_spec_for(
    domain: DomainKind,
) -> VocabularySpec:
    return VOCABULARY_SPECS[
        domain
    ]
