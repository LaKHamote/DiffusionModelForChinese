import argparse
from pathlib import Path

import torch

from src.data.text_corpus import load_frozen_vocabulary
from src.diffusion.forward import MaskForwardProcess
from src.diffusion.schedule import LinearMaskSchedule
from src.diffusion.time import UniformTimeSampler
from src.encoding.candidates import clean_candidate_ids
from src.models.absorbing_score import AbsorbingScoreModel
from src.models.transformer import (
    ScoreTransformer,
    TransformerConfig,
    count_trainable_parameters,
)
from src.training.losses.score_entropy import AbsorbingScoreEntropyLoss
from src.training.pretrain_trainer import (
    PretrainStepLog,
    PretrainTrainerConfig,
    run_pretrain_training,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("corpus", type=Path, help="cleaned corpus parquet")
    parser.add_argument(
        "--vocab",
        type=Path,
        default=Path("data/vocab/pretrain_char_vocab.json"),
    )
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--max-steps", type=int, default=None)

    parser.add_argument("--d-model", type=int, default=768)
    parser.add_argument("--n-heads", type=int, default=12)
    parser.add_argument("--n-layers", type=int, default=12)
    parser.add_argument("--ff-dim", type=int, default=3072)
    parser.add_argument("--max-len", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)

    parser.add_argument("--batch-size", type=int, default=96)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--noise-seed", type=int, default=42)
    parser.add_argument("--time-epsilon", type=float, default=1e-3)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--checkpoint-every", type=int, default=1000)
    parser.add_argument("--shuffle-buffer-size", type=int, default=10_000)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument(
        "--amp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "bf16 mixed precision (autocast, no grad scaler needed). "
            "Supported on L4/A100; disable with --no-amp on older GPUs "
            "(e.g. T4) that lack fast bf16 tensor cores."
        ),
    )

    parser.add_argument(
        "--device", choices=("auto", "cpu", "cuda"), default="auto"
    )
    args = parser.parse_args()

    device = _resolve_device(args.device)
    vocab = load_frozen_vocabulary(args.vocab)
    candidate_ids = clean_candidate_ids(vocab)

    model_config = TransformerConfig(
        vocab_size=len(vocab),
        pad_id=vocab.pad_id,
        max_len=args.max_len,
        d_model=args.d_model,
        n_heads=args.n_heads,
        n_layers=args.n_layers,
        ff_dim=args.ff_dim,
        dropout=args.dropout,
    )
    backbone = ScoreTransformer(model_config)
    model = AbsorbingScoreModel(
        backbone=backbone, candidate_ids=candidate_ids
    ).to(device)

    print(
        f"device={device} vocab_size={len(vocab)} "
        f"params={count_trainable_parameters(model):,} amp={args.amp}"
    )

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    schedule = LinearMaskSchedule()
    time_sampler = UniformTimeSampler(epsilon=args.time_epsilon)
    forward_process = MaskForwardProcess(
        schedule=schedule, mask_id=vocab.mask_id, pad_id=vocab.pad_id
    )
    loss_fn = AbsorbingScoreEntropyLoss(
        schedule=schedule,
        vocab_size=len(vocab),
        candidate_ids=candidate_ids,
    ).to(device)

    trainer_config = PretrainTrainerConfig(
        batch_size=args.batch_size,
        max_grad_norm=args.max_grad_norm,
        noise_seed=args.noise_seed,
        log_every=args.log_every,
        checkpoint_every=args.checkpoint_every,
        shuffle_buffer_size=args.shuffle_buffer_size,
        num_workers=args.num_workers,
        amp_dtype=torch.bfloat16 if args.amp else None,
    )

    final_step = run_pretrain_training(
        model=model,
        vocabulary=vocab,
        model_config=model_config,
        corpus_path=args.corpus,
        optimizer=optimizer,
        time_sampler=time_sampler,
        forward_process=forward_process,
        loss_fn=loss_fn,
        config=trainer_config,
        checkpoint_dir=args.run_dir,
        max_steps=args.max_steps,
        resume_from=args.resume,
        on_step=_log_step,
    )

    print(f"stopped at step {final_step}")


def _log_step(log: PretrainStepLog) -> None:
    print(
        f"step={log.step:>8} tokens={log.tokens_seen:>13,} "
        f"loss={log.loss:.4f} loss_ema={log.loss_ema:.4f} "
        f"masked={log.masked_fraction:.3f} t={log.mean_t:.3f}"
    )


def _resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return torch.device(requested)


if __name__ == "__main__":
    main()
