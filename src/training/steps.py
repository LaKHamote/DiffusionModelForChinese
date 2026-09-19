import math
from dataclasses import dataclass

import torch
from torch import nn
from torch.optim import Optimizer

from src.diffusion.forward import (
    MaskForwardProcess,
)
from src.diffusion.time import (
    UniformTimeSampler,
)
from src.encoding.depths import (
    noisy_depth_ids,
)
from src.training.batch import (
    TrainingBatch,
)
from src.training.losses.score_entropy import (
    AbsorbingScoreEntropyLoss,
)


class TrainingStepError(ValueError):
    pass


@dataclass(frozen=True)
class TrainStepResult:
    loss: float
    mean_t: float
    masked_fraction: float
    grad_norm: float | None


@dataclass(frozen=True)
class EvalStepResult:
    loss: float
    losses_by_time: tuple[
        tuple[float, float],
        ...
    ]
    masked_fraction: float


@dataclass(frozen=True)
class EvaluationNoiseConfig:
    times: tuple[float, ...] = (
        0.2,
        0.5,
        0.8,
    )
    seed: int = 42

    def __post_init__(self) -> None:
        if not self.times:
            raise TrainingStepError(
                "evaluation times "
                "cannot be empty"
            )

        for t in self.times:
            if (
                isinstance(t, bool)
                or not isinstance(
                    t,
                    (int, float),
                )
                or not math.isfinite(t)
                or not 0 < t < 1
            ):
                raise TrainingStepError(
                    "evaluation times must "
                    "satisfy 0 < t < 1"
                )

        if (
            len(self.times)
            != len(set(self.times))
        ):
            raise TrainingStepError(
                "evaluation times cannot "
                "contain duplicates"
            )

        if (
            isinstance(self.seed, bool)
            or not isinstance(
                self.seed,
                int,
            )
            or self.seed < 0
        ):
            raise TrainingStepError(
                "evaluation seed must be "
                "a non-negative integer"
            )


def train_step(
    *,
    model: nn.Module,
    batch: TrainingBatch,
    optimizer: Optimizer,
    time_sampler: UniformTimeSampler,
    forward_process: MaskForwardProcess,
    loss_fn: AbsorbingScoreEntropyLoss,
    generator: torch.Generator | None = None,
    max_grad_norm: float | None = None,
) -> TrainStepResult:
    if max_grad_norm is not None:
        if (
            isinstance(
                max_grad_norm,
                bool,
            )
            or not isinstance(
                max_grad_norm,
                (int, float),
            )
            or not math.isfinite(
                max_grad_norm
            )
            or max_grad_norm <= 0
        ):
            raise TrainingStepError(
                "max_grad_norm must be "
                "finite and positive"
            )

    model.train()

    optimizer.zero_grad(
        set_to_none=True
    )

    t = time_sampler.sample(
        batch_size=batch.x0.shape[0],
        device=batch.x0.device,
        generator=generator,
    )

    noisy = forward_process.sample(
        batch.x0,
        t,
        generator=generator,
    )

    depth_ids = noisy_depth_ids(
        batch.depths,
        noisy.masked_positions,
    )

    log_scores = model(
        noisy.x_t,
        t,
        depth_ids,
    )

    loss = loss_fn(
        log_scores,
        batch.x0,
        noisy.masked_positions,
        t,
    )

    if not torch.isfinite(loss):
        raise TrainingStepError(
            "training loss is not finite"
        )

    loss.backward()

    grad_norm = None

    if max_grad_norm is not None:
        norm = (
            torch.nn.utils
            .clip_grad_norm_(
                model.parameters(),
                max_norm=max_grad_norm,
                error_if_nonfinite=True,
            )
        )

        grad_norm = float(
            norm.detach().item()
        )

    optimizer.step()

    return TrainStepResult(
        loss=float(
            loss.detach().item()
        ),
        mean_t=float(
            t.detach().mean().item()
        ),
        masked_fraction=(
            _masked_fraction(
                noisy.masked_positions,
                batch.attention_mask,
            )
        ),
        grad_norm=grad_norm,
    )


@torch.no_grad()
def eval_step(
    *,
    model: nn.Module,
    batch: TrainingBatch,
    forward_process: MaskForwardProcess,
    loss_fn: AbsorbingScoreEntropyLoss,
    config: EvaluationNoiseConfig,
) -> EvalStepResult:
    was_training = model.training

    model.eval()

    losses = []
    masked_count = 0
    active_count = 0

    try:
        for index, time in enumerate(
            config.times
        ):
            t = torch.full(
                (
                    batch.x0.shape[0],
                ),
                float(time),
                dtype=torch.float32,
                device=batch.x0.device,
            )

            generator = torch.Generator(
                device=batch.x0.device
            )

            generator.manual_seed(
                config.seed + index
            )

            noisy = forward_process.sample(
                batch.x0,
                t,
                generator=generator,
            )

            depth_ids = noisy_depth_ids(
                batch.depths,
                noisy.masked_positions,
            )

            log_scores = model(
                noisy.x_t,
                t,
                depth_ids,
            )

            loss = loss_fn(
                log_scores,
                batch.x0,
                noisy.masked_positions,
                t,
            )

            if not torch.isfinite(
                loss
            ):
                raise TrainingStepError(
                    "evaluation loss "
                    "is not finite"
                )

            losses.append(
                (
                    float(time),
                    float(
                        loss.item()
                    ),
                )
            )

            masked_count += int(
                noisy.masked_positions
                .sum()
                .item()
            )

            active_count += int(
                batch.attention_mask
                .sum()
                .item()
            )

    finally:
        model.train(
            was_training
        )

    return EvalStepResult(
        loss=(
            sum(
                loss
                for _, loss
                in losses
            )
            / len(losses)
        ),
        losses_by_time=tuple(
            losses
        ),
        masked_fraction=(
            masked_count
            / active_count
        ),
    )


def _masked_fraction(
    masked_positions: torch.Tensor,
    attention_mask: torch.Tensor,
) -> float:
    active_count = int(
        attention_mask.sum().item()
    )

    if active_count == 0:
        raise TrainingStepError(
            "batch contains no "
            "active positions"
        )

    return (
        masked_positions.sum().item()
        / active_count
    )
