from pathlib import Path

from src.data.dataset import load_gold_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = PROJECT_ROOT / "data" / "processed"

EXPECTED_SIZES = {
    "train": 2400,
    "valid": 300,
    "test": 300,
}


def describe_gold_round_trip() -> None:

    def context_all_processed_splits() -> None:

        def it_round_trips_all_3000_examples() -> None:
            total = 0

            for name, expected_size in EXPECTED_SIZES.items():
                examples = load_gold_dataset(
                    DATA_ROOT / f"{name}.jsonl"
                )

                assert len(examples) == expected_size
                total += len(examples)

            assert total == 3000

        def it_preserves_observed_corpus_limits() -> None:
            examples = tuple(
                example
                for name in EXPECTED_SIZES
                for example in load_gold_dataset(
                    DATA_ROOT / f"{name}.jsonl"
                )
            )

            assert max(
                len(example.sequence.tokens)
                for example in examples
            ) == 18

            assert max(
                max(example.sequence.depths)
                for example in examples
            ) == 3

        def it_contains_the_known_depth_three_case() -> None:
            examples = load_gold_dataset(
                DATA_ROOT / "test.jsonl"
            )

            example = next(
                example
                for example in examples
                if example.word == "越来越"
            )

            assert max(
                example.sequence.depths
            ) == 3

            assert example.sequence.tokens[0] == "PRA"
