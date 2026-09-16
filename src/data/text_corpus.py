"""
Pretraining streaming data pipeline (Chinese text).

Unlike GoldExample/ModelSequence (src/encoding/sequence.py), which
requires each sequence to be exactly one complete SWWC expression ending
in a single trailing END, this streams one long token sequence across
many documents (END marks each document boundary) and chops it into
uniform max_len windows -- the standard "packed sequences" approach for
LM pretraining, so every window is full (no padding, attention_mask is
always all-True) except possibly a dropped leftover remainder at the
very end of a shard.
"""
import json
import random
from pathlib import Path
from typing import Iterator, Optional

import pyarrow.parquet as pq
import torch
from torch.utils.data import IterableDataset, get_worker_info

from src.encoding.vocabulary import ModelVocabulary
from src.training.batch import TrainingBatch


def load_frozen_vocabulary(path: str | Path) -> ModelVocabulary:
    with Path(path).open(encoding="utf-8") as f:
        morphemes = json.load(f)
    return ModelVocabulary(morphemes=morphemes)


class StreamingCharCorpus(IterableDataset):

    def __init__(
        self,
        parquet_path: str | Path,
        *,
        vocabulary: ModelVocabulary,
        window_len: int,
        shuffle_buffer_size: int = 10_000,
        seed: int = 42,
        max_row_groups: Optional[int] = None,
    ) -> None:
        if window_len <= 0:
            raise ValueError("window_len must be positive")
        if shuffle_buffer_size < 0:
            raise ValueError(
                "shuffle_buffer_size must be non-negative"
            )

        self.parquet_path = str(parquet_path)
        self.vocabulary = vocabulary
        self.window_len = window_len
        self.shuffle_buffer_size = shuffle_buffer_size
        self.seed = seed
        self.max_row_groups = max_row_groups
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        # keep track of the current epoch for reshuffling the data stream
        self._epoch = epoch

    def _row_group_order(self, epoch_seed: int) -> list[int]:
        pf = pq.ParquetFile(self.parquet_path)
        n = pf.num_row_groups
        if self.max_row_groups is not None:
            n = min(n, self.max_row_groups)
        order = list(range(n))
        random.Random(epoch_seed).shuffle(order)

        worker_info = get_worker_info()
        if worker_info is not None:
            # disjoint shard per DataLoader worker
            order = order[
                worker_info.id :: worker_info.num_workers
            ]
        return order

    def _token_stream(self, epoch_seed: int) -> Iterator[int]:
        """
        Yields a single long stream of token ids across all documents
        in the corpus, with each document's tokens followed by one END id.
        """
        pf = pq.ParquetFile(self.parquet_path)
        end_id = self.vocabulary.end_id
        unk_id = self.vocabulary.unk_id

        for rg_index in self._row_group_order(epoch_seed):
            batch = pf.read_row_group(
                rg_index, columns=["text"]
            )
            for text in batch.column("text").to_pylist():
                if not text:
                    continue
                for token_id in self.vocabulary.encode(text, strict=False):
                    if token_id != unk_id: # remove UNK (OOV)
                        yield token_id
                yield end_id

    def _windows(self, epoch_seed: int) -> Iterator[torch.Tensor]:
        buffer: list[int] = []
        for token_id in self._token_stream(epoch_seed):
            buffer.append(token_id)
            if len(buffer) == self.window_len:
                yield torch.tensor(buffer, dtype=torch.long)
                buffer = []

    def __iter__(self) -> Iterator[torch.Tensor]:
        worker_info = get_worker_info()
        worker_id = (
            worker_info.id if worker_info is not None else 0
        )
        epoch_seed = self.seed + worker_id + self._epoch * 1_000_003

        windows = self._windows(epoch_seed)

        if self.shuffle_buffer_size == 0:
            yield from windows
            return

        rng = random.Random(epoch_seed)
        reservoir: list[torch.Tensor] = []

        for window in windows:
            if len(reservoir) < self.shuffle_buffer_size:
                reservoir.append(window)
                continue
            index = rng.randrange(self.shuffle_buffer_size)
            yield reservoir[index]
            reservoir[index] = window

        rng.shuffle(reservoir)
        yield from reservoir


def collate_windows(windows: list[torch.Tensor]) -> TrainingBatch:
    """ Deixando o comentario aqui pois precisei de ajuda do claude
    DataLoader collate_fn: stacks windows into a TrainingBatch. Every
    window is exactly window_len (StreamingCharCorpus never yields a
    short one), so attention_mask is always all-True -- there is no
    padding in pretraining batches.
    """
    x0 = torch.stack(windows, dim=0)
    attention_mask = torch.ones_like(x0, dtype=torch.bool)
    return TrainingBatch(x0=x0, attention_mask=attention_mask)
