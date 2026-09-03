from collections.abc import Sequence

from src.encoding.tokens import (
    END_TOKEN,
    MASK_TOKEN,
    MODEL_SPECIAL_TOKENS,
    PAD_TOKEN,
    SUBST_TOKEN,
    UNK_TOKEN,
)
from src.swwc.symbols import (
    DELIMITERS,
    DIRECTION_MARKERS,
    SUPPORTED_OPERATORS,
    SWWC_RESERVED_SYMBOLS,
)


DEFAULT_MODEL_OPERATORS = SUPPORTED_OPERATORS

NON_MORPHEME_TOKENS = (
    MODEL_SPECIAL_TOKENS
    + SWWC_RESERVED_SYMBOLS
)

assert len(NON_MORPHEME_TOKENS) == len(
    set(NON_MORPHEME_TOKENS)
)


class VocabularyError(ValueError):
    pass


class ModelVocabulary:
    def __init__(
        self,
        morphemes: Sequence[str] = (),
        *,
        operators: Sequence[str] = DEFAULT_MODEL_OPERATORS,
    ) -> None:
        self.operators = tuple(operators)
        self.morphemes = tuple(morphemes)

        self._validate_operators()
        self._validate_morphemes()

        self.reserved_tokens = (
            MODEL_SPECIAL_TOKENS
            + self.operators
            + DIRECTION_MARKERS
            + DELIMITERS
        )

        self.tokens = (
            self.reserved_tokens
            + self.morphemes
        )

        self.token_to_id = {
            token: index
            for index, token in enumerate(self.tokens)
        }

        self.id_to_token = self.tokens

        self.pad_id = self.token_to_id[PAD_TOKEN]
        self.mask_id = self.token_to_id[MASK_TOKEN]
        self.end_id = self.token_to_id[END_TOKEN]
        self.subst_id = self.token_to_id[SUBST_TOKEN]
        self.unk_id = self.token_to_id[UNK_TOKEN]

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
            for token in DIRECTION_MARKERS
        )

        self.delimiter_ids = frozenset(
            self.token_to_id[token]
            for token in DELIMITERS
        )

        self.morpheme_ids = frozenset(
            self.token_to_id[token]
            for token in self.morphemes
        )

    def __len__(self) -> int:
        return len(self.tokens)

    def __contains__(
        self,
        token: str,
    ) -> bool:
        return token in self.token_to_id

    def encode(
        self,
        tokens: Sequence[str],
        *,
        strict: bool = True,
    ) -> tuple[int, ...]:
        encoded = []

        for position, token in enumerate(tokens):
            token_id = self.token_to_id.get(token)

            if token_id is None:
                if strict:
                    raise VocabularyError(
                        f"unknown token {token!r} "
                        f"at position {position}"
                    )

                token_id = self.unk_id

            encoded.append(token_id)

        return tuple(encoded)

    def decode(
        self,
        token_ids: Sequence[int],
    ) -> tuple[str, ...]:
        decoded = []

        for position, token_id in enumerate(token_ids):
            if (
                isinstance(token_id, bool)
                or not isinstance(token_id, int)
                or token_id < 0
                or token_id >= len(self.tokens)
            ):
                raise VocabularyError(
                    f"invalid token id {token_id!r} "
                    f"at position {position}"
                )

            decoded.append(
                self.id_to_token[token_id]
            )

        return tuple(decoded)

    def _validate_operators(self) -> None:
        if len(self.operators) != len(set(self.operators)):
            raise VocabularyError(
                "model operator list contains duplicates"
            )

        unsupported = (
            set(self.operators)
            - set(SUPPORTED_OPERATORS)
        )

        if unsupported:
            raise VocabularyError(
                "unsupported model operators: "
                f"{sorted(unsupported)!r}"
            )

    def _validate_morphemes(self) -> None:
        if len(self.morphemes) != len(set(self.morphemes)):
            raise VocabularyError(
                "morpheme vocabulary contains duplicates"
            )

        for morpheme in self.morphemes:
            if (
                not isinstance(morpheme, str)
                or not morpheme
            ):
                raise VocabularyError(
                    "morphemes must be non-empty strings"
                )

            if morpheme in NON_MORPHEME_TOKENS:
                raise VocabularyError(
                    f"morpheme {morpheme!r} collides "
                    "with a reserved token"
                )
