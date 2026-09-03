from collections.abc import Sequence

import torch
from torch import Tensor, nn

from src.diffusion.schedule import LinearMaskSchedule


class ScoreEntropyError(ValueError):
    pass


class AbsorbingScoreEntropyLoss(nn.Module):
    def __init__(
        self,
        *,
        schedule: LinearMaskSchedule,
        vocab_size: int,
        candidate_ids: Sequence[int],
    ) -> None:
        super().__init__()

        if (
            isinstance(vocab_size, bool)
            or not isinstance(vocab_size, int)
            or vocab_size <= 0
        ):
            raise ScoreEntropyError(
                "vocab_size must be a positive integer"
            )

        candidate_ids = tuple(candidate_ids)

        if not candidate_ids:
            raise ScoreEntropyError(
                "candidate_ids cannot be empty"
            )

        if len(candidate_ids) != len(set(candidate_ids)):
            raise ScoreEntropyError(
                "candidate_ids contain duplicates"
            )

        for token_id in candidate_ids:
            if (
                isinstance(token_id, bool)
                or not isinstance(token_id, int)
                or token_id < 0
                or token_id >= vocab_size
            ):
                raise ScoreEntropyError(
                    f"invalid candidate id {token_id!r}"
                )

        candidate_mask = torch.zeros(
            vocab_size,
            dtype=torch.bool,
        )

        candidate_mask[
            torch.tensor(
                candidate_ids,
                dtype=torch.long,
            )
        ] = True

        self.schedule = schedule
        self.vocab_size = vocab_size

        self.register_buffer(
            "candidate_mask",
            candidate_mask,
        )

    def forward(
        self,
        log_scores: Tensor,
        x0: Tensor,
        masked_positions: Tensor,
        t: Tensor,
        *,
        reduction: str = "mean",
    ) -> Tensor:
        self._validate_inputs(
            log_scores=log_scores,
            x0=x0,
            masked_positions=masked_positions,
            t=t,
        )

        t = self._batch_time(
            t=t,
            batch_size=x0.shape[0],
        )

        mask_probability = (
            self.schedule.mask_probability(t)
        )

        if torch.any(
            (mask_probability <= 0)
            | (mask_probability >= 1)
        ):
            raise ScoreEntropyError(
                "score entropy training requires 0 < t < 1"
            )

        keep_probability = (
            1.0 - mask_probability
        )

        ratio = (
            keep_probability
            / mask_probability
        )

        hazard = self.schedule.hazard_rate(
            t
        )

        candidate_log_scores = log_scores[
            ...,
            self.candidate_mask,
        ]

        positive_term = (
            candidate_log_scores
            .exp()
            .sum(dim=-1)
        )

        target_log_score = torch.gather(
            log_scores,
            dim=-1,
            index=x0.unsqueeze(-1),
        ).squeeze(-1)

        constant_term = (
            ratio
            * (
                ratio.log()
                - 1.0
            )
        )

        per_position = (
            positive_term
            - ratio[:, None] * target_log_score
            + constant_term[:, None]
        )

        per_position = (
            hazard[:, None]
            * per_position
        )

        per_position = torch.where(
            masked_positions,
            per_position,
            torch.zeros_like(per_position),
        )

        if reduction == "none":
            return per_position

        per_example = per_position.sum(
            dim=-1
        )

        if reduction == "sum":
            return per_example.sum()

        if reduction == "mean":
            return per_example.mean()

        raise ScoreEntropyError(
            f"unknown reduction {reduction!r}"
        )

    def _batch_time(
        self,
        *,
        t: Tensor,
        batch_size: int,
    ) -> Tensor:
        if t.ndim == 0:
            return t.expand(batch_size)

        if (
            t.ndim != 1
            or t.shape[0] != batch_size
        ):
            raise ScoreEntropyError(
                "t must be scalar or have shape [batch]"
            )

        return t

    def _validate_inputs(
        self,
        *,
        log_scores: Tensor,
        x0: Tensor,
        masked_positions: Tensor,
        t: Tensor,
    ) -> None:
        if not isinstance(log_scores, Tensor):
            raise ScoreEntropyError(
                "log_scores must be a torch.Tensor"
            )

        if not log_scores.is_floating_point():
            raise ScoreEntropyError(
                "log_scores must use a floating dtype"
            )

        if log_scores.ndim != 3:
            raise ScoreEntropyError(
                "log_scores must have shape "
                "[batch, sequence, vocabulary]"
            )

        if log_scores.shape[-1] != self.vocab_size:
            raise ScoreEntropyError(
                "log_scores vocabulary dimension "
                "does not match vocab_size"
            )

        if x0.dtype != torch.long:
            raise ScoreEntropyError(
                "x0 must use torch.long"
            )

        if x0.ndim != 2:
            raise ScoreEntropyError(
                "x0 must have shape [batch, sequence]"
            )

        if (
            log_scores.shape[:2]
            != x0.shape
        ):
            raise ScoreEntropyError(
                "log_scores and x0 shapes are incompatible"
            )

        if (
            masked_positions.dtype
            != torch.bool
            or masked_positions.shape
            != x0.shape
        ):
            raise ScoreEntropyError(
                "masked_positions must be boolean "
                "with the same shape as x0"
            )

        if not isinstance(t, Tensor):
            raise ScoreEntropyError(
                "t must be a torch.Tensor"
            )

        if not t.is_floating_point():
            raise ScoreEntropyError(
                "t must use a floating dtype"
            )

        if (
            log_scores.device != x0.device
            or x0.device != masked_positions.device
            or t.device != x0.device
            or self.candidate_mask.device != x0.device
        ):
            raise ScoreEntropyError(
                "all tensors must be on the same device"
            )

        if torch.any(
            (x0 < 0)
            | (x0 >= self.vocab_size)
        ):
            raise ScoreEntropyError(
                "x0 contains invalid token ids"
            )

        valid_targets = self.candidate_mask[
            x0
        ]

        if torch.any(
            masked_positions
            & ~valid_targets
        ):
            raise ScoreEntropyError(
                "a masked target is not a clean candidate"
            )
