import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor, nn

from src.diffusion.schedule import LinearMaskSchedule


class ReverseSamplerError(ValueError):
    pass


@dataclass(frozen=True)
class ReverseTraceStep:
    step: int
    time: float
    x_t: Tensor
    remaining_masks: int


@dataclass(frozen=True)
class ReverseSample:
    x0: Tensor
    remaining_masks: tuple[int, ...]
    clipped_reveal_probabilities: int
    trace: tuple[ReverseTraceStep, ...] = ()


class MaskReverseSampler:
    def __init__(
        self,
        *,
        schedule: LinearMaskSchedule,
        vocab_size: int,
        candidate_ids: Sequence[int],
        mask_id: int,
        pad_id: int,
        sampling_epsilon: float = 1e-3,
    ) -> None:
        if (
            isinstance(vocab_size, bool)
            or not isinstance(vocab_size, int)
            or vocab_size <= 0
        ):
            raise ReverseSamplerError(
                "vocab_size must be a positive integer"
            )

        if (
            isinstance(sampling_epsilon, bool)
            or not isinstance(
                sampling_epsilon,
                (int, float),
            )
            or not math.isfinite(
                sampling_epsilon
            )
            or not 0 < sampling_epsilon < 0.5
        ):
            raise ReverseSamplerError(
                "sampling_epsilon must satisfy "
                "0 < epsilon < 0.5"
            )

        self.vocab_size = vocab_size
        self.sampling_epsilon = float(
            sampling_epsilon
        )

        self.mask_id = self._validate_token_id(
            mask_id,
            name="mask_id",
        )

        self.pad_id = self._validate_token_id(
            pad_id,
            name="pad_id",
        )

        if self.mask_id == self.pad_id:
            raise ReverseSamplerError(
                "mask_id and pad_id must be different"
            )

        candidate_ids = tuple(
            candidate_ids
        )

        if not candidate_ids:
            raise ReverseSamplerError(
                "candidate_ids cannot be empty"
            )

        if len(candidate_ids) != len(
            set(candidate_ids)
        ):
            raise ReverseSamplerError(
                "candidate_ids contain duplicates"
            )

        for token_id in candidate_ids:
            self._validate_token_id(
                token_id,
                name="candidate id",
            )

        if self.mask_id in candidate_ids:
            raise ReverseSamplerError(
                "MASK cannot be a clean candidate"
            )

        if self.pad_id in candidate_ids:
            raise ReverseSamplerError(
                "PAD cannot be a clean candidate"
            )

        self.schedule = schedule
        self.candidate_ids = candidate_ids

        self._candidate_ids = torch.tensor(
            candidate_ids,
            dtype=torch.long,
        )

    @torch.no_grad()
    def sample(
        self,
        *,
        model: nn.Module,
        attention_mask: Tensor,
        steps: int,
        generator: torch.Generator | None = None,
        return_trace: bool = False,
        known_tokens: Tensor | None = None, # adaptacao para processo de infilling
        known_mask: Tensor | None = None,
    ) -> ReverseSample:
        self._validate_attention_mask(
            attention_mask
        )

        if (
            isinstance(steps, bool)
            or not isinstance(steps, int)
            or steps <= 0
        ):
            raise ReverseSamplerError(
                "steps must be a positive integer"
            )

        self._validate_known(
            attention_mask=attention_mask,
            known_tokens=known_tokens,
            known_mask=known_mask,
        )

        device = attention_mask.device

        candidate_ids = self._candidate_ids.to(
            device=device
        )

        x_t = torch.where(
            attention_mask,
            torch.full(
                attention_mask.shape,
                self.mask_id,
                dtype=torch.long,
                device=device,
            ),
            torch.full(
                attention_mask.shape,
                self.pad_id,
                dtype=torch.long,
                device=device,
            ),
        )

        # adaptacao para infilling: se houver tokens conhecidos,
        # substitui os tokens mascarados pelos tokens conhecidos
        if known_mask is not None:
            x_t = torch.where(
                known_mask.to(device=device),
                known_tokens.to(
                    device=device,
                    dtype=torch.long,
                ),
                x_t,
            )

        times = torch.linspace(
            1.0 - self.sampling_epsilon,
            0.0,
            steps + 1,
            device=device,
            dtype=torch.float32,
        )

        initial_masks = self._remaining_masks(
            x_t,
            attention_mask,
        )

        remaining_masks = [
            initial_masks
        ]

        trace = []

        if return_trace:
            trace.append(
                ReverseTraceStep(
                    step=0,
                    time=float(
                        times[0].item()
                    ),
                    x_t=x_t.clone(),
                    remaining_masks=initial_masks,
                )
            )

        clipped_count = 0

        was_training = model.training
        model.eval()

        try:
            for index in range(
                steps
            ):
                current_t = times[
                    index
                ]

                earlier_t = times[
                    index + 1
                ]

                still_masked = (
                    (x_t == self.mask_id)
                    & attention_mask
                )

                if not torch.any(
                    still_masked
                ):
                    remaining = 0

                    remaining_masks.append(
                        remaining
                    )

                    if return_trace:
                        trace.append(
                            ReverseTraceStep(
                                step=index + 1,
                                time=float(
                                    earlier_t.item()
                                ),
                                x_t=x_t.clone(),
                                remaining_masks=remaining,
                            )
                        )

                    continue

                log_scores = model(
                    x_t,
                    current_t,
                )

                self._validate_log_scores(
                    log_scores=log_scores,
                    x_t=x_t,
                )

                masked_indices = (
                    still_masked.nonzero(
                        as_tuple=False
                    )
                )

                candidate_log_scores = (
                    log_scores[
                        still_masked
                    ].index_select(
                        dim=-1,
                        index=candidate_ids,
                    )
                )

                if index == steps - 1:
                    selected = torch.ones(
                        candidate_log_scores.shape[0],
                        dtype=torch.bool,
                        device=device,
                    )

                else:
                    scale = (
                        self.schedule
                        .reverse_score_scale(
                            current_t=current_t,
                            earlier_t=earlier_t,
                        )
                    )

                    log_score_sum = (
                        torch.logsumexp(
                            candidate_log_scores,
                            dim=-1,
                        )
                    )

                    log_reveal = (
                        log_score_sum
                        + torch.log(
                            scale
                        )
                    )

                    clipped_count += int(
                        (
                            log_reveal > 0
                        )
                        .sum()
                        .item()
                    )

                    reveal_probability = (
                        torch.exp(
                            torch.minimum(
                                log_reveal,
                                torch.zeros_like(
                                    log_reveal
                                ),
                            )
                        )
                    )

                    random_values = torch.rand(
                        reveal_probability.shape,
                        device=device,
                        generator=generator,
                    )

                    selected = (
                        random_values
                        < reveal_probability
                    )

                if torch.any(
                    selected
                ):
                    selected_logits = (
                        candidate_log_scores[
                            selected
                        ]
                    )

                    probabilities = (
                        torch.softmax(
                            selected_logits,
                            dim=-1,
                        )
                    )

                    sampled_indices = (
                        torch.multinomial(
                            probabilities,
                            num_samples=1,
                            replacement=True,
                            generator=generator,
                        )
                        .squeeze(-1)
                    )

                    sampled_tokens = (
                        candidate_ids[
                            sampled_indices
                        ]
                    )

                    selected_positions = (
                        masked_indices[
                            selected
                        ]
                    )

                    x_t[
                        selected_positions[:, 0],
                        selected_positions[:, 1],
                    ] = sampled_tokens

                remaining = (
                    self._remaining_masks(
                        x_t,
                        attention_mask,
                    )
                )

                remaining_masks.append(
                    remaining
                )

                if return_trace:
                    trace.append(
                        ReverseTraceStep(
                            step=index + 1,
                            time=float(
                                earlier_t.item()
                            ),
                            x_t=x_t.clone(),
                            remaining_masks=remaining,
                        )
                    )

        finally:
            model.train(
                was_training
            )

        if torch.any(
            (x_t == self.mask_id)
            & attention_mask
        ):
            raise ReverseSamplerError(
                "reverse process ended with "
                "active MASK tokens"
            )

        if torch.any(
            (~attention_mask)
            & (x_t != self.pad_id)
        ):
            raise ReverseSamplerError(
                "reverse process modified PAD positions"
            )

        return ReverseSample(
            x0=x_t,
            remaining_masks=tuple(
                remaining_masks
            ),
            clipped_reveal_probabilities=(
                clipped_count
            ),
            trace=tuple(
                trace
            ),
        )

    def _remaining_masks(
        self,
        x: Tensor,
        attention_mask: Tensor,
    ) -> int:
        return int(
            (
                (x == self.mask_id)
                & attention_mask
            )
            .sum()
            .item()
        )

    def _validate_token_id(
        self,
        token_id: int,
        *,
        name: str,
    ) -> int:
        if (
            isinstance(token_id, bool)
            or not isinstance(token_id, int)
            or token_id < 0
            or token_id >= self.vocab_size
        ):
            raise ReverseSamplerError(
                f"{name} must be a valid vocabulary id"
            )

        return token_id

    def _validate_known(
        self,
        *,
        attention_mask: Tensor,
        known_tokens: Tensor | None,
        known_mask: Tensor | None,
    ) -> None:
        """ adaptacao para infilling: valida known_tokens e known_mask, se fornecidos """
        if known_tokens is None and known_mask is None:
            return

        if known_tokens is None or known_mask is None:
            raise ReverseSamplerError(
                "known_tokens and known_mask must be "
                "provided together"
            )

        if not isinstance(
            known_tokens,
            Tensor,
        ) or not isinstance(
            known_mask,
            Tensor,
        ):
            raise ReverseSamplerError(
                "known_tokens and known_mask must be "
                "torch.Tensor"
            )

        if known_mask.dtype != torch.bool:
            raise ReverseSamplerError(
                "known_mask must be boolean"
            )

        if (
            known_mask.shape != attention_mask.shape
            or known_tokens.shape != attention_mask.shape
        ):
            raise ReverseSamplerError(
                "known_tokens and known_mask must have "
                "the same shape as attention_mask"
            )

        if torch.any(
            known_mask.to(device=attention_mask.device)
            & ~attention_mask
        ):
            raise ReverseSamplerError(
                "known_mask cannot mark padding "
                "positions as known"
            )

        known_values = known_tokens[known_mask]

        if known_values.numel() == 0:
            return

        allowed = self._candidate_ids.to(
            device=known_values.device
        )

        if not torch.all(
            torch.isin(
                known_values,
                allowed,
            )
        ):
            raise ReverseSamplerError(
                "known_tokens may only use clean "
                "candidate ids (no MASK/PAD)"
            )

    def _validate_attention_mask(
        self,
        attention_mask: Tensor,
    ) -> None:
        if not isinstance(
            attention_mask,
            Tensor,
        ):
            raise ReverseSamplerError(
                "attention_mask must be a torch.Tensor"
            )

        if attention_mask.dtype != torch.bool:
            raise ReverseSamplerError(
                "attention_mask must be boolean"
            )

        if attention_mask.ndim != 2:
            raise ReverseSamplerError(
                "attention_mask must have shape "
                "[batch, sequence]"
            )

        if (
            attention_mask.shape[0] == 0
            or attention_mask.shape[1] == 0
        ):
            raise ReverseSamplerError(
                "attention_mask cannot have empty dimensions"
            )

        if not torch.all(
            attention_mask.any(
                dim=1
            )
        ):
            raise ReverseSamplerError(
                "every example must contain "
                "at least one active position"
            )

    def _validate_log_scores(
        self,
        *,
        log_scores: Tensor,
        x_t: Tensor,
    ) -> None:
        if not isinstance(
            log_scores,
            Tensor,
        ):
            raise ReverseSamplerError(
                "model must return a torch.Tensor"
            )

        if not log_scores.is_floating_point():
            raise ReverseSamplerError(
                "model log_scores must be floating point"
            )

        if log_scores.shape != (
            *x_t.shape,
            self.vocab_size,
        ):
            raise ReverseSamplerError(
                "model must return log_scores with shape "
                "[batch, sequence, vocabulary]"
            )

        if not torch.all(
            torch.isfinite(
                log_scores
            )
        ):
            raise ReverseSamplerError(
                "model returned non-finite log_scores"
            )
