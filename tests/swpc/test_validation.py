import pytest

from src.swpc.validation import (
    RecordValidationError,
    is_valid_record,
    validate_record,
)


def describe_swpc_record_validation() -> None:

    def context_valid_record() -> None:

        def it_accepts_a_single_component() -> None:
            record = {
                "hanzi_id": 9,
                "char": "画",
                "freq": 0.0405,
                "tokens": [
                    "Gl",
                    "END",
                ],
                "depths": [
                    0,
                    0,
                ],
            }

            validated = validate_record(
                record
            )

            assert (
                validated.hanzi_id
                == 9
            )

            assert (
                validated.char
                == "画"
            )

            assert (
                validated.expression.symbol
                == "Gl"
            )

        def it_accepts_a_recursive_structure() -> None:
            record = {
                "hanzi_id": 1097,
                "char": "楚",
                "freq": 0.0,
                "tokens": [
                    "TB",
                    "‡",
                    "<",
                    "LR",
                    "/",
                    "<",
                    "Ss",
                    ",",
                    "Ss",
                    ">",
                    ",",
                    "Ns",
                    ">",
                    "END",
                ],
                "depths": [
                    0,
                    0,
                    0,
                    1,
                    1,
                    1,
                    2,
                    1,
                    2,
                    1,
                    0,
                    1,
                    0,
                    0,
                ],
            }

            validated = validate_record(
                record
            )

            assert (
                validated.expression.symbol
                == "TB"
            )

            assert (
                validated.expression.children[0].symbol
                == "LR"
            )

        def it_accepts_hc_with_variable_arity() -> None:
            record = {
                "hanzi_id": 866,
                "char": "爽",
                "freq": 0.0,
                "tokens": [
                    "HC",
                    "<",
                    "Dd",
                    ",",
                    "Rr",
                    ",",
                    "Rr",
                    ",",
                    "Rr",
                    ",",
                    "Rr",
                    ">",
                    "END",
                ],
                "depths": [
                    0,
                    0,
                    1,
                    0,
                    1,
                    0,
                    1,
                    0,
                    1,
                    0,
                    1,
                    0,
                    0,
                ],
            }

            validated = validate_record(
                record
            )

            assert len(
                validated.expression.children
            ) == 5

    def context_end_token() -> None:

        def it_rejects_missing_end() -> None:
            record = {
                "hanzi_id": 9,
                "char": "画",
                "freq": 0.0,
                "tokens": [
                    "Gl",
                ],
                "depths": [
                    0,
                ],
            }

            with pytest.raises(
                RecordValidationError,
                match="must end",
            ):
                validate_record(
                    record
                )

        def it_rejects_multiple_end_tokens() -> None:
            record = {
                "hanzi_id": 9,
                "char": "画",
                "freq": 0.0,
                "tokens": [
                    "Gl",
                    "END",
                    "END",
                ],
                "depths": [
                    0,
                    0,
                    0,
                ],
            }

            with pytest.raises(
                RecordValidationError
            ):
                validate_record(
                    record
                )

        def it_rejects_nonzero_end_depth() -> None:
            record = {
                "hanzi_id": 9,
                "char": "画",
                "freq": 0.0,
                "tokens": [
                    "Gl",
                    "END",
                ],
                "depths": [
                    0,
                    1,
                ],
            }

            with pytest.raises(
                RecordValidationError,
                match="depth 0",
            ):
                validate_record(
                    record
                )

    def context_depths() -> None:

        def it_rejects_length_mismatch() -> None:
            record = {
                "hanzi_id": 9,
                "char": "画",
                "freq": 0.0,
                "tokens": [
                    "Gl",
                    "END",
                ],
                "depths": [
                    0,
                ],
            }

            with pytest.raises(
                RecordValidationError,
                match="same length",
            ):
                validate_record(
                    record
                )

        def it_rejects_incorrect_structural_depths() -> None:
            record = {
                "hanzi_id": 3306,
                "char": "宪",
                "freq": 0.0,
                "tokens": [
                    "TB",
                    "/",
                    "<",
                    "Pf",
                    ",",
                    "Ok",
                    ">",
                    "END",
                ],
                "depths": [
                    0,
                    0,
                    0,
                    0,
                    0,
                    1,
                    0,
                    0,
                ],
            }

            with pytest.raises(
                RecordValidationError,
                match="depth round-trip",
            ):
                validate_record(
                    record
                )

    def context_invalid_swpc() -> None:

        def it_rejects_an_odd_length_leaf() -> None:
            record = {
                "hanzi_id": 2264,
                "char": "脓",
                "freq": 0.0,
                "tokens": [
                    "LR",
                    "/",
                    "<",
                    "Ee",
                    ",",
                    "p",
                    ">",
                    "END",
                ],
                "depths": [
                    0,
                    0,
                    0,
                    1,
                    0,
                    1,
                    0,
                    0,
                ],
            }

            assert not is_valid_record(
                record
            )

            with pytest.raises(
                RecordValidationError,
                match="invalid SWPC leaf",
            ):
                validate_record(
                    record
                )

        def it_rejects_malformed_structural_tokens() -> None:
            record = {
                "hanzi_id": 3196,
                "char": "熟",
                "freq": 0.0,
                "tokens": [
                    "TB‡",
                    "/",
                    "<",
                    "LR",
                    "‡",
                    "<",
                    "Oc",
                    ",",
                    "Vq",
                    ">",
                    ",",
                    "Oy",
                    ">",
                    "END",
                ],
                "depths": [
                    0,
                    0,
                    0,
                    1,
                    1,
                    1,
                    2,
                    1,
                    2,
                    1,
                    0,
                    1,
                    0,
                    0,
                ],
            }

            assert not is_valid_record(
                record
            )
