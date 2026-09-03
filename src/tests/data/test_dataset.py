import json

import pytest

from src.data.dataset import (
    DatasetError,
    load_gold_dataset,
)


def describe_gold_dataset() -> None:

    def context_valid_jsonl() -> None:

        def it_loads_and_round_trips_structure(
            tmp_path,
        ) -> None:
            path = tmp_path / "gold.jsonl"

            record = {
                "word": "计算机",
                "freq": 0.0045,
                "tokens": [
                    "MH-CLS",
                    "/",
                    "<",
                    "计算",
                    ",",
                    "机",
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
                path
            )

            assert len(examples) == 1
            assert examples[0].word == "计算机"

    def context_invalid_depths() -> None:

        def it_rejects_depth_round_trip_mismatch(
            tmp_path,
        ) -> None:
            path = tmp_path / "gold.jsonl"

            record = {
                "word": "计算机",
                "freq": 0.0045,
                "tokens": [
                    "MH-CLS",
                    "/",
                    "<",
                    "计算",
                    ",",
                    "机",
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

            with pytest.raises(DatasetError):
                load_gold_dataset(path)
