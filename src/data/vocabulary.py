"""Construção dos vocabulários dos domínios estruturais."""

from collections.abc import Sequence
from pathlib import Path

from src.data.morphemes import (
    build_morpheme_inventory,
)
from src.data.records import GoldExample
from src.domain import DomainKind
from src.encoding.domain_spec import (
    vocabulary_spec_for,
)
from src.encoding.tokens import (
    MODEL_SPECIAL_TOKENS,
)
from src.encoding.vocabulary import (
    ModelVocabulary,
)
from src.swpc.primitives import (
    load_primitive_matrix,
)
from src.swpc.vocabulary import (
    build_swpc_vocabulary,
)


class DomainVocabularyError(ValueError):
    pass


def build_domain_vocabulary(
    examples: Sequence[GoldExample],
    *,
    domain: DomainKind | str,
    primitive_matrix_path: (
        str | Path | None
    ) = None,
) -> ModelVocabulary:
    try:
        resolved_domain = DomainKind(domain)
    except (TypeError, ValueError) as error:
        raise DomainVocabularyError(
            f"unsupported domain {domain!r}"
        ) from error

    # Domínio original SWWC.
    if resolved_domain is DomainKind.SWWC:
        morphemes = build_morpheme_inventory(
            examples
        )

        return ModelVocabulary(
            domain=DomainKind.SWWC,
            content_tokens=morphemes,
        )

    # Domínio original SWPC.
    if resolved_domain is DomainKind.SWPC:
        if primitive_matrix_path is None:
            raise DomainVocabularyError(
                "SWPC vocabulary requires "
                "primitive_matrix_path"
            )

        matrix = load_primitive_matrix(
            Path(primitive_matrix_path)
        )

        return build_swpc_vocabulary(
            (
                example.sequence.tokens
                for example in examples
            ),
            primitive_matrix=matrix,
        )

    # Novo domínio combinado SWPC-SWWC.
    if resolved_domain is DomainKind.SWPC_SWWC:
        spec = vocabulary_spec_for(
            DomainKind.SWPC_SWWC
        )

        reserved = (
            set(MODEL_SPECIAL_TOKENS)
            | set(spec.forbidden_content_tokens)
        )

        # Os operadores, direções e delimitadores
        # já são definidos pela VocabularySpec.
        #
        # Aqui coletamos somente as primitivas SWPC
        # presentes nas sequências combinadas.
        content_tokens = tuple(sorted({
            token
            for example in examples
            for token in example.sequence.tokens
            if token not in reserved
        }))

        return ModelVocabulary(
            domain=DomainKind.SWPC_SWWC,
            content_tokens=content_tokens,
        )

    raise DomainVocabularyError(
        f"unsupported domain {resolved_domain!r}"
    )
