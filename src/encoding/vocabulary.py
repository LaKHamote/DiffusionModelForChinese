from collections.abc import Sequence

from src.domain import DomainKind
from src.encoding.domain_spec import (
    SWWC_VOCABULARY_SPEC,
    VocabularySpec,
    vocabulary_spec_for,
)
from src.encoding.tokens import (
    END_TOKEN,
    MASK_TOKEN,
    MODEL_SPECIAL_TOKENS,
    PAD_TOKEN,
    SUBST_TOKEN,
    UNK_TOKEN,
)


DEFAULT_MODEL_OPERATORS = (
    SWWC_VOCABULARY_SPEC.supported_operators
)

NON_MORPHEME_TOKENS = (
    MODEL_SPECIAL_TOKENS
    + SWWC_VOCABULARY_SPEC.forbidden_content_tokens
)

assert len(
    NON_MORPHEME_TOKENS
) == len(
    set(
        NON_MORPHEME_TOKENS
    )
)


class VocabularyError(ValueError):
    pass


class ModelVocabulary:
    def __init__(
        self,
        morphemes: Sequence[str] = (),
        *,
        content_tokens: Sequence[str] | None = None,
        domain: DomainKind | str = DomainKind.SWWC,
        operators: Sequence[str] | None = None,
        direction_markers: Sequence[str] | None = None,
        delimiters: Sequence[str] | None = None,
    ) -> None:
        try:
            self.domain = DomainKind(
                domain
            )
        except ValueError as error:
            raise VocabularyError(
                f"unsupported domain {domain!r}"
            ) from error

        self.spec = vocabulary_spec_for(
            self.domain
        )

        if (
            content_tokens is not None
            and morphemes
        ):
            raise VocabularyError(
                "provide either morphemes or "
                "content_tokens, not both"
            )

        if content_tokens is None:
            content_tokens = morphemes

        self.operators = tuple(
            self.spec.supported_operators
            if operators is None
            else operators
        )

        self.direction_markers = tuple(
            self.spec.direction_markers
            if direction_markers is None
            else direction_markers
        )

        self.delimiters = tuple(
            self.spec.delimiters
            if delimiters is None
            else delimiters
        )

        self.content_tokens = tuple(
            content_tokens
        )

        # Compatibility with the original SWWC-facing API.
        #
        # For SWWC, content tokens are morphemes.
        # For SWPC, content tokens are primitive codes,
        # simplified variants, and macro references.
        self.morphemes = self.content_tokens

        self._validate_operators()
        self._validate_direction_markers()
        self._validate_delimiters()
        self._validate_content_tokens()

        self.reserved_tokens = (
            MODEL_SPECIAL_TOKENS
            + self.operators
            + self.direction_markers
            + self.delimiters
        )

        self.tokens = (
            self.reserved_tokens
            + self.content_tokens
        )

        self.token_to_id = {
            token: index
            for index, token in enumerate(
                self.tokens
            )
        }

        self.id_to_token = (
            self.tokens
        )

        self.pad_id = self.token_to_id[
            PAD_TOKEN
        ]

        self.mask_id = self.token_to_id[
            MASK_TOKEN
        ]

        self.end_id = self.token_to_id[
            END_TOKEN
        ]

        self.subst_id = self.token_to_id[
            SUBST_TOKEN
        ]

        self.unk_id = self.token_to_id[
            UNK_TOKEN
        ]

        self.special_ids = frozenset(
            self.token_to_id[token]
            for token in MODEL_SPECIAL_TOKENS
        )

        self.operator_ids = frozenset(
            self.token_to_id[token]
            for token in self.operators
        )

        self.direction_ids = frozenset(
            self.token_to_id[token]
            for token in self.direction_markers
        )

        self.delimiter_ids = frozenset(
            self.token_to_id[token]
            for token in self.delimiters
        )

        self.content_ids = frozenset(
            self.token_to_id[token]
            for token in self.content_tokens
        )

        # Compatibility with existing SWWC code.
        self.morpheme_ids = (
            self.content_ids
        )

    def __len__(self) -> int:
        return len(
            self.tokens
        )

    def __contains__(
        self,
        token: str,
    ) -> bool:
        return (
            token
            in self.token_to_id
        )

    def encode(
        self,
        tokens: Sequence[str],
        *,
        strict: bool = True,
    ) -> tuple[int, ...]:
        encoded = []

        for position, token in enumerate(
            tokens
        ):
            token_id = (
                self.token_to_id.get(
                    token
                )
            )

            if token_id is None:
                if strict:
                    raise VocabularyError(
                        f"unknown token {token!r} "
                        f"at position {position}"
                    )

                token_id = (
                    self.unk_id
                )

            encoded.append(
                token_id
            )

        return tuple(
            encoded
        )

    def decode(
        self,
        token_ids: Sequence[int],
    ) -> tuple[str, ...]:
        decoded = []

        for position, token_id in enumerate(
            token_ids
        ):
            if (
                isinstance(
                    token_id,
                    bool,
                )
                or not isinstance(
                    token_id,
                    int,
                )
                or token_id < 0
                or token_id >= len(
                    self.tokens
                )
            ):
                raise VocabularyError(
                    f"invalid token id "
                    f"{token_id!r} "
                    f"at position {position}"
                )

            decoded.append(
                self.id_to_token[
                    token_id
                ]
            )

        return tuple(
            decoded
        )

    def _validate_operators(
        self,
    ) -> None:
        self._validate_syntax_tokens(
            name="operator",
            values=self.operators,
            allowed=(
                self.spec.supported_operators
            ),
        )

    def _validate_direction_markers(
        self,
    ) -> None:
        self._validate_syntax_tokens(
            name="direction marker",
            values=self.direction_markers,
            allowed=(
                self.spec.direction_markers
            ),
        )

    def _validate_delimiters(
        self,
    ) -> None:
        self._validate_syntax_tokens(
            name="delimiter",
            values=self.delimiters,
            allowed=(
                self.spec.delimiters
            ),
        )

    def _validate_syntax_tokens(
        self,
        *,
        name: str,
        values: tuple[str, ...],
        allowed: tuple[str, ...],
    ) -> None:
        if len(values) != len(
            set(
                values
            )
        ):
            raise VocabularyError(
                f"model {name} list "
                "contains duplicates"
            )

        unsupported = (
            set(values)
            - set(allowed)
        )

        if unsupported:
            raise VocabularyError(
                f"unsupported model {name}s: "
                f"{sorted(unsupported)!r}"
            )

    def _validate_content_tokens(
        self,
    ) -> None:
        if len(
            self.content_tokens
        ) != len(
            set(
                self.content_tokens
            )
        ):
            raise VocabularyError(
                "content vocabulary contains duplicates"
            )

        forbidden = frozenset(
            MODEL_SPECIAL_TOKENS
            + self.spec.forbidden_content_tokens
        )

        for token in self.content_tokens:
            if (
                not isinstance(
                    token,
                    str,
                )
                or not token
            ):
                raise VocabularyError(
                    "content tokens must be "
                    "non-empty strings"
                )

            if token in forbidden:
                raise VocabularyError(
                    f"content token {token!r} "
                    "collides with a reserved token"
                )
