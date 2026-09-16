from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch

from src.diffusion.forward import MaskForwardProcess
from src.diffusion.schedule import LinearMaskSchedule
from src.diffusion.time import UniformTimeSampler
from src.encoding.candidates import clean_candidate_ids
from src.encoding.vocabulary import ModelVocabulary
from src.models.absorbing_score import AbsorbingScoreModel
from src.models.transformer import ScoreTransformer, TransformerConfig
from src.training.losses.score_entropy import AbsorbingScoreEntropyLoss
from src.training.pretrain_trainer import (
    PretrainTrainerConfig,
    PretrainTrainerError,
    run_pretrain_training,
)

WINDOW = 8


def _write_corpus(path: Path) -> None:
    texts = ["很多好的" * 20 for _ in range(50)]
    pq.write_table(
        pa.table({"text": texts, "source": ["t"] * len(texts)}), path
    )


def _vocabulary() -> ModelVocabulary:
    return ModelVocabulary(morphemes=("很", "多", "好", "的"))


def _build_model(vocab: ModelVocabulary, candidate_ids: tuple[int, ...]):
    config = TransformerConfig(
        vocab_size=len(vocab),
        pad_id=vocab.pad_id,
        max_len=WINDOW,
        d_model=16,
        n_heads=2,
        n_layers=2,
        ff_dim=32,
    )
    backbone = ScoreTransformer(config)
    model = AbsorbingScoreModel(backbone=backbone, candidate_ids=candidate_ids)
    return model, config


def _components(vocab: ModelVocabulary, candidate_ids: tuple[int, ...]):
    schedule = LinearMaskSchedule()
    return {
        "time_sampler": UniformTimeSampler(epsilon=1e-3),
        "forward_process": MaskForwardProcess(
            schedule=schedule, mask_id=vocab.mask_id, pad_id=vocab.pad_id
        ),
        "loss_fn": AbsorbingScoreEntropyLoss(
            schedule=schedule, vocab_size=len(vocab), candidate_ids=candidate_ids
        ),
    }


def describe_run_pretrain_training() -> None:

    def context_a_fresh_run() -> None:

        def it_stops_at_max_steps_and_checkpoints_on_schedule(
            tmp_path: Path,
        ) -> None:
            corpus_path = tmp_path / "corpus.parquet"
            _write_corpus(corpus_path)
            vocab = _vocabulary()
            candidate_ids = clean_candidate_ids(vocab)
            model, model_config = _build_model(vocab, candidate_ids)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            checkpoint_dir = tmp_path / "ckpts"

            final_step = run_pretrain_training(
                model=model,
                vocabulary=vocab,
                model_config=model_config,
                corpus_path=corpus_path,
                optimizer=optimizer,
                config=PretrainTrainerConfig(
                    batch_size=4,
                    checkpoint_every=5,
                    shuffle_buffer_size=10,
                    num_workers=0,
                ),
                checkpoint_dir=checkpoint_dir,
                max_steps=12,
                **_components(vocab, candidate_ids),
            )

            assert final_step == 12
            names = {p.name for p in checkpoint_dir.glob("*.pt")}
            assert names == {"step_5.pt", "step_10.pt", "latest.pt"}

        def it_reports_progress_through_on_step(tmp_path: Path) -> None:
            corpus_path = tmp_path / "corpus.parquet"
            _write_corpus(corpus_path)
            vocab = _vocabulary()
            candidate_ids = clean_candidate_ids(vocab)
            model, model_config = _build_model(vocab, candidate_ids)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

            logs = []
            run_pretrain_training(
                model=model,
                vocabulary=vocab,
                model_config=model_config,
                corpus_path=corpus_path,
                optimizer=optimizer,
                config=PretrainTrainerConfig(
                    batch_size=4,
                    log_every=1,
                    checkpoint_every=100,
                    shuffle_buffer_size=10,
                    num_workers=0,
                ),
                checkpoint_dir=tmp_path / "ckpts",
                max_steps=5,
                on_step=logs.append,
                **_components(vocab, candidate_ids),
            )

            assert [log.step for log in logs] == [1, 2, 3, 4, 5]
            assert all(log.tokens_seen == log.step * 4 * WINDOW for log in logs)

    def context_resuming() -> None:

        def it_continues_from_the_saved_step_count(tmp_path: Path) -> None:
            corpus_path = tmp_path / "corpus.parquet"
            _write_corpus(corpus_path)
            vocab = _vocabulary()
            candidate_ids = clean_candidate_ids(vocab)
            checkpoint_dir = tmp_path / "ckpts"

            model, model_config = _build_model(vocab, candidate_ids)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            run_pretrain_training(
                model=model,
                vocabulary=vocab,
                model_config=model_config,
                corpus_path=corpus_path,
                optimizer=optimizer,
                config=PretrainTrainerConfig(
                    batch_size=4,
                    checkpoint_every=5,
                    shuffle_buffer_size=10,
                    num_workers=0,
                ),
                checkpoint_dir=checkpoint_dir,
                max_steps=12,
                **_components(vocab, candidate_ids),
            )

            model2, model_config2 = _build_model(vocab, candidate_ids)
            optimizer2 = torch.optim.AdamW(model2.parameters(), lr=1e-3)
            logs2 = []
            final_step = run_pretrain_training(
                model=model2,
                vocabulary=vocab,
                model_config=model_config2,
                corpus_path=corpus_path,
                optimizer=optimizer2,
                config=PretrainTrainerConfig(
                    batch_size=4,
                    log_every=1,
                    checkpoint_every=100,
                    shuffle_buffer_size=10,
                    num_workers=0,
                ),
                checkpoint_dir=checkpoint_dir,
                max_steps=15,
                resume_from=checkpoint_dir / "latest.pt",
                on_step=logs2.append,
                **_components(vocab, candidate_ids),
            )

            assert final_step == 15
            assert [log.step for log in logs2] == [13, 14, 15]

        def it_restores_the_exact_checkpointed_weights(
            tmp_path: Path,
        ) -> None:
            corpus_path = tmp_path / "corpus.parquet"
            _write_corpus(corpus_path)
            vocab = _vocabulary()
            candidate_ids = clean_candidate_ids(vocab)
            checkpoint_dir = tmp_path / "ckpts"

            model, model_config = _build_model(vocab, candidate_ids)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            run_pretrain_training(
                model=model,
                vocabulary=vocab,
                model_config=model_config,
                corpus_path=corpus_path,
                optimizer=optimizer,
                config=PretrainTrainerConfig(
                    batch_size=4,
                    checkpoint_every=5,
                    shuffle_buffer_size=10,
                    num_workers=0,
                ),
                checkpoint_dir=checkpoint_dir,
                max_steps=10,
                **_components(vocab, candidate_ids),
            )
            trained_state = {
                k: v.clone() for k, v in model.state_dict().items()
            }

            # a resume call whose max_steps equals the checkpointed step
            # returns immediately -- no further training, so the model's
            # weights right after this call must be exactly what was
            # checkpointed, not a fresh init and not further-trained.
            fresh_model, fresh_config = _build_model(vocab, candidate_ids)
            fresh_optimizer = torch.optim.AdamW(
                fresh_model.parameters(), lr=1e-3
            )
            final_step = run_pretrain_training(
                model=fresh_model,
                vocabulary=vocab,
                model_config=fresh_config,
                corpus_path=corpus_path,
                optimizer=fresh_optimizer,
                config=PretrainTrainerConfig(
                    batch_size=4, checkpoint_every=100, num_workers=0
                ),
                checkpoint_dir=checkpoint_dir,
                max_steps=10,
                resume_from=checkpoint_dir / "latest.pt",
                **_components(vocab, candidate_ids),
            )

            assert final_step == 10
            for key, value in fresh_model.state_dict().items():
                assert torch.equal(value, trained_state[key])

        def it_rejects_a_model_config_mismatch(tmp_path: Path) -> None:
            corpus_path = tmp_path / "corpus.parquet"
            _write_corpus(corpus_path)
            vocab = _vocabulary()
            candidate_ids = clean_candidate_ids(vocab)
            checkpoint_dir = tmp_path / "ckpts"

            model, model_config = _build_model(vocab, candidate_ids)
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
            run_pretrain_training(
                model=model,
                vocabulary=vocab,
                model_config=model_config,
                corpus_path=corpus_path,
                optimizer=optimizer,
                config=PretrainTrainerConfig(
                    batch_size=4, checkpoint_every=5, num_workers=0
                ),
                checkpoint_dir=checkpoint_dir,
                max_steps=5,
                **_components(vocab, candidate_ids),
            )

            other_model, other_config = _build_model(vocab, candidate_ids)
            different_config = TransformerConfig(
                vocab_size=other_config.vocab_size,
                pad_id=other_config.pad_id,
                max_len=other_config.max_len,
                d_model=other_config.d_model * 2,
                n_heads=other_config.n_heads,
                n_layers=other_config.n_layers,
                ff_dim=other_config.ff_dim,
            )
            other_optimizer = torch.optim.AdamW(
                other_model.parameters(), lr=1e-3
            )

            try:
                run_pretrain_training(
                    model=other_model,
                    vocabulary=vocab,
                    model_config=different_config,
                    corpus_path=corpus_path,
                    optimizer=other_optimizer,
                    config=PretrainTrainerConfig(
                        batch_size=4, checkpoint_every=100, num_workers=0
                    ),
                    checkpoint_dir=checkpoint_dir,
                    max_steps=6,
                    resume_from=checkpoint_dir / "latest.pt",
                    **_components(vocab, candidate_ids),
                )
            except PretrainTrainerError:
                pass
            else:
                raise AssertionError(
                    "expected PretrainTrainerError"
                )
