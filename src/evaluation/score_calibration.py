from dataclasses import dataclass

import torch
from torch import Tensor, nn

from src.diffusion.forward import MaskForwardProcess
from src.encoding.candidates import clean_candidate_ids
from src.encoding.vocabulary import ModelVocabulary


@dataclass(frozen=True)
class ScoreCalibrationLevel:
    time: float
    expected_score_sum: float
    mean_score_sum: float
    median_score_sum: float
    mean_log_error: float
    masked_positions: int


@dataclass(frozen=True)
class ScoreCalibrationResult:
    levels: tuple[ScoreCalibrationLevel, ...]


@torch.no_grad()
def evaluate_score_calibration(
    *,
    model: nn.Module,
    x0: Tensor,
    vocabulary: ModelVocabulary,
    forward_process: MaskForwardProcess,
    times: tuple[float, ...] = (
        0.2,
        0.5,
        0.8,
    ),
    seed: int = 42,
) -> ScoreCalibrationResult:
    candidate_ids = torch.tensor(
        clean_candidate_ids(vocabulary),
        dtype=torch.long,
        device=x0.device,
    )

    levels = []

    was_training = model.training
    model.eval()

    try:
        for index, time in enumerate(times):
            t = torch.full(
                (x0.shape[0],),
                time,
                dtype=torch.float32,
                device=x0.device,
            )

            generator = torch.Generator(
                device=x0.device
            )
            generator.manual_seed(
                seed + index
            )

            noisy = forward_process.sample(
                x0,
                t,
                generator=generator,
            )

            log_scores = model(
                noisy.x_t,
                t,
            )

            masked_scores = log_scores[
                noisy.masked_positions
            ]

            if masked_scores.shape[0] == 0:
                continue

            candidate_log_scores = (
                masked_scores.index_select(
                    dim=-1,
                    index=candidate_ids,
                )
            )

            score_sums = (
                candidate_log_scores
                .exp()
                .sum(dim=-1)
            )

            expected = (
                (1.0 - time)
                / time
            )

            expected_tensor = torch.full_like(
                score_sums,
                expected,
            )

            mean_log_error = (
                (
                    score_sums.log()
                    - expected_tensor.log()
                )
                .abs()
                .mean()
                .item()
            )

            levels.append(
                ScoreCalibrationLevel(
                    time=time,
                    expected_score_sum=expected,
                    mean_score_sum=float(
                        score_sums.mean().item()
                    ),
                    median_score_sum=float(
                        score_sums.median().item()
                    ),
                    mean_log_error=float(
                        mean_log_error
                    ),
                    masked_positions=(
                        score_sums.numel()
                    ),
                )
            )

    finally:
        model.train(
            was_training
        )

    return ScoreCalibrationResult(
        levels=tuple(levels)
    )
