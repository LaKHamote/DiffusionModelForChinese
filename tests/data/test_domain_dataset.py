import json

import pytest

from src.data.dataset import (
    DatasetError,
    load_gold_dataset,
)
from src.domain import DomainKind


def describe_domain_gold_dataset() -> None:

    def context_swpc() -> None:

        def it_loads_char_as_the_example_text(
            tmp_path,
        ) -> None:
            path = (
                tmp_path
                / "swpc.jsonl"
            )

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
                    0,
                ],
            }

            path.write_text(
                json.dumps(
                    record,
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )

            examples = load_gold_dataset(
                path,
                domain=DomainKind.SWPC,
            )

            assert len(
                examples
            ) == 1

            assert (
                examples[0].word
                == "画"
            )

            assert (
                examples[0].sequence.tokens
                == (
                    "Gl",
                    "END",
                )
            )

        def it_validates_swpc_structure(
            tmp_path,
        ) -> None:
            path = (
                tmp_path
                / "swpc.jsonl"
            )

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
                    1,
                    0,
                    1,
                    0,
                    0,
                ],
            }

            path.write_text(
                json.dumps(
                    record,
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )

            examples = load_gold_dataset(
                path,
                domain=DomainKind.SWPC,
            )

            assert (
                examples[0].word
                == "宪"
            )

        def it_rejects_invalid_swpc_depths(
            tmp_path,
        ) -> None:
            path = (
                tmp_path
                / "bad.jsonl"
            )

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

            path.write_text(
                json.dumps(
                    record,
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )

            with pytest.raises(
                DatasetError,
                match="depth round-trip",
            ):
                load_gold_dataset(
                    path,
                    domain=DomainKind.SWPC,
                )
