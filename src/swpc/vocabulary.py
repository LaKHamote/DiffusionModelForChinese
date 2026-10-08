from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from src.domain import DomainKind
from src.encoding.tokens import (
    MODEL_SPECIAL_TOKENS,
)
from src.encoding.vocabulary import (
    ModelVocabulary,
)
from src.swpc.primitives import (
    EXPECTED_PRIMITIVE_CODES,
    PrimitiveMatrix,
    is_macro_reference,
    is_primitive_code,
    is_simplified_variant,
    macro_reference_base,
    simplified_variant_base,
)
from src.swpc.symbols import (
    SWPC_RESERVED_SYMBOLS,
)


class SwpcVocabularyError(ValueError):
    pass


@dataclass(frozen=True)
class SwpcContentInventory:
    primitive_codes: tuple[str, ...]
    simplified_variants: tuple[str, ...]
    macro_references: tuple[str, ...]

    @property
    def tokens(
        self,
    ) -> tuple[str, ...]:
        return (
            self.primitive_codes
            + self.simplified_variants
            + self.macro_references
        )


def build_swpc_content_inventory(
    token_sequences: Iterable[
        Sequence[str]
    ],
    *,
    primitive_matrix: PrimitiveMatrix,
) -> SwpcContentInventory:
    matrix_codes = frozenset(
        primitive_matrix.codes
    )

    expected_codes = frozenset(
        EXPECTED_PRIMITIVE_CODES
    )

    if matrix_codes != expected_codes:
        raise SwpcVocabularyError(
            "primitive matrix does not match "
            "the canonical 26x26 code space"
        )

    simplified_variants = set()
    macro_references = set()

    reserved = frozenset(
        MODEL_SPECIAL_TOKENS
        + SWPC_RESERVED_SYMBOLS
    )

    for sequence in token_sequences:
        for token in sequence:
            if token in reserved:
                continue

            if is_primitive_code(
                token
            ):
                if token not in matrix_codes:
                    raise SwpcVocabularyError(
                        f"primitive {token!r} "
                        "is not present in the "
                        "canonical matrix"
                    )

                continue

            if is_simplified_variant(
                token
            ):
                base = (
                    simplified_variant_base(
                        token
                    )
                )

                if (
                    base is None
                    or base
                    not in matrix_codes
                ):
                    raise SwpcVocabularyError(
                        f"simplified variant "
                        f"{token!r} references "
                        "an unknown primitive"
                    )

                simplified_variants.add(
                    token
                )

                continue

            if is_macro_reference(
                token
            ):
                base = (
                    macro_reference_base(
                        token
                    )
                )

                if (
                    base is None
                    or base
                    not in matrix_codes
                ):
                    raise SwpcVocabularyError(
                        f"macro reference "
                        f"{token!r} references "
                        "an unknown primitive"
                    )

                macro_references.add(
                    token
                )

                continue

            raise SwpcVocabularyError(
                f"unexpected SWPC content "
                f"token {token!r}"
            )

    return SwpcContentInventory(
        primitive_codes=(
            EXPECTED_PRIMITIVE_CODES
        ),
        simplified_variants=tuple(
            sorted(
                simplified_variants
            )
        ),
        macro_references=tuple(
            sorted(
                macro_references
            )
        ),
    )


def build_swpc_vocabulary(
    token_sequences: Iterable[
        Sequence[str]
    ],
    *,
    primitive_matrix: PrimitiveMatrix,
) -> ModelVocabulary:
    inventory = (
        build_swpc_content_inventory(
            token_sequences,
            primitive_matrix=(
                primitive_matrix
            ),
        )
    )

    return ModelVocabulary(
        domain=DomainKind.SWPC,
        content_tokens=inventory.tokens,
    )
