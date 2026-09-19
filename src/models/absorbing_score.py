import math
from collections.abc import Sequence

import torch
from torch import Tensor, nn

from src.diffusion.schedule import (
    LinearMaskSchedule,
)


class ScoreParameterizationError(ValueError):
    pass


class AbsorbingScoreModel(nn.Module):
    def __init__(
        self,
        *,
        backbone: nn.Module,
        candidate_ids: Sequence[int],
        schedule: LinearMaskSchedule | None = None,
    ) -> None:
        super().__init__()

        config = getattr(
            backbone,
            "config",
            None,
        )

        if config is None:
            raise ScoreParameterizationError(
                "backbone must expose config"
            )

        vocab_size = getattr(
            config,
            "vocab_size",
            None,
        )

        if (
            isinstance(vocab_size, bool)
            or not isinstance(vocab_size, int)
            or vocab_size <= 0
        ):
            raise ScoreParameterizationError(
                "backbone config must expose "
                "a positive vocab_size"
            )

        candidate_ids = tuple(
            candidate_ids
        )

        if not candidate_ids:
            raise ScoreParameterizationError(
                "candidate_ids cannot be empty"
            )

        if (
            len(candidate_ids)
            != len(set(candidate_ids))
        ):
            raise ScoreParameterizationError(
                "candidate_ids contain duplicates"
            )

        for token_id in candidate_ids:
            if (
                isinstance(token_id, bool)
                or not isinstance(token_id, int)
                or token_id < 0
                or token_id >= vocab_size
            ):
                raise ScoreParameterizationError(
                    "candidate_ids contain "
                    "an invalid vocabulary id"
                )

        if schedule is None:
            schedule = LinearMaskSchedule()

        if not isinstance(
            schedule,
            LinearMaskSchedule,
        ):
            raise ScoreParameterizationError(
                "schedule must be a "
                "LinearMaskSchedule"
            )

        self.backbone = backbone
        self.schedule = schedule
        self.candidate_count = len(
            candidate_ids
        )

        self.register_buffer(
            "_candidate_ids",
            torch.tensor(
                candidate_ids,
                dtype=torch.long,
            ),
            persistent=False,
        )

    @property
    def config(self):
        return self.backbone.config

    @property
    def candidate_ids(
        self,
    ) -> tuple[int, ...]:
        return tuple(
            self._candidate_ids.tolist()
        )

    def forward(
        self,
        x_t: Tensor,
        t: Tensor,
        depth_ids: Tensor | None = None,
    ) -> Tensor:
        time = self._normalize_time(
            t,
            batch_size=x_t.shape[0],
            device=x_t.device,
        )

        if depth_ids is None:
            raw_log_scores = (
                self.backbone(
                    x_t,
                    time,
                )
            )
        else:
            raw_log_scores = (
                self.backbone(
                    x_t,
                    time,
                    depth_ids,
                )
            )

        expected_shape = (
            *x_t.shape,
            self.config.vocab_size,
        )

        if (
            raw_log_scores.shape
            != expected_shape
        ):
            raise ScoreParameterizationError(
                "backbone returned an invalid shape"
            )

        if not torch.all(
            torch.isfinite(
                raw_log_scores
            )
        ):
            raise ScoreParameterizationError(
                "backbone returned non-finite values"
            )

        mask_probability = (
            self.schedule
            .mask_probability(
                time
            )
        )

        keep_probability = (
            self.schedule
            .keep_probability(
                time
            )
        )

        if torch.any(
            mask_probability <= 0
        ):
            raise ScoreParameterizationError(
                "score parameterization requires "
                "positive mask probability"
            )

        if torch.any(
            keep_probability <= 0
        ):
            raise ScoreParameterizationError(
                "score parameterization requires "
                "positive keep probability"
            )

        log_ratio = (
            torch.log(
                keep_probability
            )
            - torch.log(
                mask_probability
            )
        )

        base_log_score = (
            log_ratio
            - math.log(
                self.candidate_count
            )
        )

        log_scores = (
            raw_log_scores
            + base_log_score[
                :,
                None,
                None,
            ].to(
                dtype=(
                    raw_log_scores.dtype
                )
            )
        )

        log_scores = log_scores.scatter(
            dim=-1,
            index=x_t.unsqueeze(-1),
            value=0.0,
        )

        return log_scores

    def _normalize_time(
        self,
        t: Tensor,
        *,
        batch_size: int,
        device: torch.device,
    ) -> Tensor:
        if not isinstance(t, Tensor):
            raise ScoreParameterizationError(
                "time must be a torch.Tensor"
            )

        if not t.is_floating_point():
            raise ScoreParameterizationError(
                "time must use a floating dtype"
            )

        if t.device != device:
            raise ScoreParameterizationError(
                "time and tokens must use "
                "the same device"
            )

        if t.ndim == 0:
            t = t.expand(
                batch_size
            )

        if t.shape != (
            batch_size,
        ):
            raise ScoreParameterizationError(
                "time must be scalar or [batch]"
            )

        if not torch.all(
            torch.isfinite(t)
        ):
            raise ScoreParameterizationError(
                "time must be finite"
            )

        if torch.any(
            (t <= 0)
            | (t > 1)
        ):
            raise ScoreParameterizationError(
                "score parameterization "
                "requires 0 < t <= 1"
            )

        return t
