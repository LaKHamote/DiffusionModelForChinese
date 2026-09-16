from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader

from src.data.text_corpus import StreamingCharCorpus, collate_windows
from src.encoding.vocabulary import ModelVocabulary


def _write_corpus(path: Path, texts: list[str]) -> None:
    table = pa.table(
        {
            "text": texts,
            "source": ["test"] * len(texts),
        }
    )
    pq.write_table(table, path)


def _make_vocabulary() -> ModelVocabulary:
    # deliberately small: covers only a few characters, so any text
    # using other characters exercises the out-of-vocab path.
    return ModelVocabulary(morphemes=("很", "多", "好", "的"))


def describe_streaming_char_corpus() -> None:

    def context_windowing() -> None:

        def it_yields_only_full_length_windows(tmp_path: Path) -> None:
            path = tmp_path / "corpus.parquet"
            _write_corpus(path, ["很多好的" * 20])
            vocab = _make_vocabulary()

            dataset = StreamingCharCorpus(
                path,
                vocabulary=vocab,
                window_len=8,
                shuffle_buffer_size=0,
            )

            windows = list(dataset)

            assert windows
            for window in windows:
                assert window.shape == (8,)
                assert window.dtype == torch.long

        def it_inserts_end_between_documents(tmp_path: Path) -> None:
            path = tmp_path / "corpus.parquet"
            _write_corpus(path, ["很", "多"])
            vocab = _make_vocabulary()

            dataset = StreamingCharCorpus(
                path,
                vocabulary=vocab,
                window_len=4,
                shuffle_buffer_size=0,
            )

            window = next(iter(dataset))
            decoded = vocab.decode(window.tolist())

            # "很" END "多" END -- one END per document boundary
            assert decoded == ("很", "END", "多", "END")

    def context_out_of_vocabulary_characters() -> None:

        def it_never_yields_unk(tmp_path: Path) -> None:
            path = tmp_path / "corpus.parquet"
            # "獅子" is entirely outside the tiny vocabulary built above
            _write_corpus(path, ["很獅多子好獅的子" * 10])
            vocab = _make_vocabulary()

            dataset = StreamingCharCorpus(
                path,
                vocabulary=vocab,
                window_len=8,
                shuffle_buffer_size=0,
            )

            for window in dataset:
                assert not torch.any(window == vocab.unk_id)

    def context_collation() -> None:

        def it_produces_a_valid_training_batch(tmp_path: Path) -> None:
            path = tmp_path / "corpus.parquet"
            _write_corpus(path, ["很多好的" * 20])
            vocab = _make_vocabulary()

            dataset = StreamingCharCorpus(
                path,
                vocabulary=vocab,
                window_len=8,
                shuffle_buffer_size=0,
            )

            loader = DataLoader(
                dataset, batch_size=3, collate_fn=collate_windows
            )
            batch = next(iter(loader))

            assert batch.x0.shape == (3, 8)
            assert batch.attention_mask.shape == (3, 8)
            assert torch.all(batch.attention_mask)

    def context_shuffling() -> None:

        def it_still_yields_every_window_with_a_shuffle_buffer(
            tmp_path: Path,
        ) -> None:
            path = tmp_path / "corpus.parquet"
            _write_corpus(path, ["很多好的" * 50])
            vocab = _make_vocabulary()

            unshuffled = StreamingCharCorpus(
                path,
                vocabulary=vocab,
                window_len=8,
                shuffle_buffer_size=0,
            )
            shuffled = StreamingCharCorpus(
                path,
                vocabulary=vocab,
                window_len=8,
                shuffle_buffer_size=5,
                seed=42,
            )

            assert len(list(shuffled)) == len(list(unshuffled))
