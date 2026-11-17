import csv
import re
from dataclasses import dataclass
from pathlib import Path


PRIMITIVE_CODE_PATTERN = re.compile(r"^[A-Z][a-z]$")

SIMPLIFIED_VARIANT_PATTERN = re.compile(
    r"^([A-Z][a-z])([↑↓])$"
)

MACRO_REFERENCE_PATTERN = re.compile(
    r"^([A-Z][a-z])_([1-9])$"
)


EXPECTED_PRIMITIVE_CODES = tuple(
    upper + lower
    for upper in "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    for lower in "abcdefghijklmnopqrstuvwxyz"
)

EXPECTED_PRIMITIVE_CODE_SET = frozenset(
    EXPECTED_PRIMITIVE_CODES
)


class PrimitiveMatrixError(ValueError):
    pass


@dataclass(frozen=True)
class PrimitiveEntry:
    code: str
    matrix_row: str
    matrix_column: str
    primitive: str


@dataclass(frozen=True)
class PrimitiveMatrix:
    entries: tuple[PrimitiveEntry, ...]

    def __post_init__(self) -> None:
        if len(self.entries) != 676:
            raise PrimitiveMatrixError(
                "primitive matrix must contain "
                f"exactly 676 entries, got {len(self.entries)}"
            )

        codes = tuple(
            entry.code
            for entry in self.entries
        )

        if len(codes) != len(set(codes)):
            raise PrimitiveMatrixError(
                "primitive matrix contains duplicate codes"
            )

        code_set = frozenset(
            codes
        )

        missing = (
            EXPECTED_PRIMITIVE_CODE_SET
            - code_set
        )

        extra = (
            code_set
            - EXPECTED_PRIMITIVE_CODE_SET
        )

        if missing or extra:
            raise PrimitiveMatrixError(
                "primitive matrix does not cover "
                "the complete 26x26 code space: "
                f"missing={sorted(missing)!r}, "
                f"extra={sorted(extra)!r}"
            )

        for entry in self.entries:
            if (
                entry.matrix_row
                != entry.code[0]
            ):
                raise PrimitiveMatrixError(
                    f"{entry.code}: matrix row "
                    f"{entry.matrix_row!r} "
                    "does not match code prefix "
                    f"{entry.code[0]!r}"
                )

            if (
                entry.matrix_column
                != entry.code[1]
            ):
                raise PrimitiveMatrixError(
                    f"{entry.code}: matrix column "
                    f"{entry.matrix_column!r} "
                    "does not match code suffix "
                    f"{entry.code[1]!r}"
                )

            if not entry.primitive:
                raise PrimitiveMatrixError(
                    f"{entry.code}: primitive value "
                    "must be non-empty"
                )

    def __len__(self) -> int:
        return len(
            self.entries
        )

    @property
    def codes(self) -> tuple[str, ...]:
        return tuple(
            entry.code
            for entry in self.entries
        )

    def primitive_for(
        self,
        code: str,
    ) -> str:
        for entry in self.entries:
            if entry.code == code:
                return entry.primitive

        raise KeyError(
            code
        )

    def codes_for(
        self,
        primitive: str,
    ) -> tuple[str, ...]:
        return tuple(
            entry.code
            for entry in self.entries
            if entry.primitive == primitive
        )


def is_primitive_code(
    token: str,
) -> bool:
    return (
        isinstance(token, str)
        and PRIMITIVE_CODE_PATTERN.fullmatch(
            token
        )
        is not None
        and token
        in EXPECTED_PRIMITIVE_CODE_SET
    )


def simplified_variant_base(
    token: str,
) -> str | None:
    if not isinstance(
        token,
        str,
    ):
        return None

    match = (
        SIMPLIFIED_VARIANT_PATTERN.fullmatch(
            token
        )
    )

    if match is None:
        return None

    base = match.group(1)

    if not is_primitive_code(
        base
    ):
        return None

    return base


def is_simplified_variant(
    token: str,
) -> bool:
    return (
        simplified_variant_base(
            token
        )
        is not None
    )


def macro_reference_base(
    token: str,
) -> str | None:
    if not isinstance(
        token,
        str,
    ):
        return None

    match = (
        MACRO_REFERENCE_PATTERN.fullmatch(
            token
        )
    )

    if match is None:
        return None

    base = match.group(1)

    if not is_primitive_code(
        base
    ):
        return None

    return base


def macro_reference_count(
    token: str,
) -> int | None:
    if not isinstance(
        token,
        str,
    ):
        return None

    match = (
        MACRO_REFERENCE_PATTERN.fullmatch(
            token
        )
    )

    if match is None:
        return None

    base = match.group(1)

    if not is_primitive_code(
        base
    ):
        return None

    return int(
        match.group(2)
    )


def is_macro_reference(
    token: str,
) -> bool:
    return (
        macro_reference_base(
            token
        )
        is not None
    )


def load_primitive_matrix(
    path: Path,
) -> PrimitiveMatrix:
    with path.open(
        encoding="utf-8",
        newline="",
    ) as stream:
        reader = csv.DictReader(
            stream
        )

        required_columns = {
            "code",
            "matrix_row",
            "matrix_column",
            "primitive",
        }

        fieldnames = set(
            reader.fieldnames
            or ()
        )

        missing_columns = (
            required_columns
            - fieldnames
        )

        if missing_columns:
            raise PrimitiveMatrixError(
                "primitive matrix is missing "
                "columns: "
                f"{sorted(missing_columns)!r}"
            )

        entries = []

        for row_number, row in enumerate(
            reader,
            start=2,
        ):
            code = (
                row.get("code")
                or ""
            ).strip()

            matrix_row = (
                row.get(
                    "matrix_row"
                )
                or ""
            ).strip()

            matrix_column = (
                row.get(
                    "matrix_column"
                )
                or ""
            ).strip()

            primitive = (
                row.get(
                    "primitive"
                )
                or ""
            ).strip()

            if not is_primitive_code(
                code
            ):
                raise PrimitiveMatrixError(
                    f"{path}:{row_number}: "
                    "invalid primitive code "
                    f"{code!r}"
                )

            entries.append(
                PrimitiveEntry(
                    code=code,
                    matrix_row=matrix_row,
                    matrix_column=(
                        matrix_column
                    ),
                    primitive=primitive,
                )
            )

    return PrimitiveMatrix(
        entries=tuple(
            entries
        )
    )
