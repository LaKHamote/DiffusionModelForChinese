import torch
from torch import nn

from src.diffusion.sampler import MaskReverseSampler
from src.domain import DomainKind
from src.diffusion.schedule import LinearMaskSchedule
from src.encoding.candidates import clean_candidate_ids
from src.encoding.vocabulary import ModelVocabulary
from src.evaluation.generation import (
    KnownLengthGenerationConfig,
    evaluate_known_length_generation,
)


class OracleModel(nn.Module):
    def __init__(
        self,
        *,
        target: torch.Tensor,
        vocab_size: int,
    ) -> None:
        super().__init__()

        self.register_buffer(
            "target",
            target,
        )

        self.vocab_size = vocab_size

    def forward(
        self,
        x_t: torch.Tensor,
        t: torch.Tensor,
    ) -> torch.Tensor:
        if t.ndim == 0:
            time = t.expand(x_t.shape[0])
        else:
            time = t

        ratio = (1.0 - time) / time

        log_ratio = ratio.log()

        scores = torch.full(
            (
                *x_t.shape,
                self.vocab_size,
            ),
            -40.0,
            dtype=torch.float32,
            device=x_t.device,
        )

        target_scores = log_ratio[
            :,
            None,
            None,
        ].expand(
            x_t.shape[0],
            x_t.shape[1],
            1,
        )

        scores.scatter_(
            dim=-1,
            index=self.target.unsqueeze(-1),
            src=target_scores,
        )

        return scores


def describe_known_length_generation() -> None:

    def context_oracle_model() -> None:

        def it_generates_structurally_valid_sequences() -> None:
            vocabulary = ModelVocabulary(
                morphemes=(
                    "计",
                    "算",
                )
            )

            encoded = vocabulary.encode(
                (
                    "CO-SYN",
                    "/",
                    "<",
                    "计",
                    ",",
                    "算",
                    ">",
                    "END",
                )
            )

            target = torch.tensor(
                [encoded] * 8,
                dtype=torch.long,
            )

            attention_mask = torch.ones_like(
                target,
                dtype=torch.bool,
            )

            sampler = MaskReverseSampler(
                schedule=LinearMaskSchedule(),
                vocab_size=len(vocabulary),
                candidate_ids=clean_candidate_ids(vocabulary),
                mask_id=vocabulary.mask_id,
                pad_id=vocabulary.pad_id,
            )

            result = evaluate_known_length_generation(
                model=OracleModel(
                    target=target,
                    vocab_size=len(vocabulary),
                ),
                attention_mask=attention_mask,
                vocabulary=vocabulary,
                sampler=sampler,
                config=KnownLengthGenerationConfig(
                    steps=50,
                    seed=42,
                ),
            )

            assert result.sample_count == 8
            assert result.valid_count == 8
            assert result.structural_validity == 1.0
            assert result.canonical_valid_count == 8

            assert result.canonical_structural_validity == 1.0

            assert result.operator_counts == (
                (
                    "CO-SYN",
                    8,
                ),
            )

    def context_metric_semantics() -> None:

        def it_reports_only_unpaired_generation_metrics() -> None:
            fields = set(KnownLengthGenerationResultFields())

            assert "structural_validity" in fields
            assert "token_accuracy" not in fields
            assert "exact_sequence_accuracy" not in fields
            assert "structural_accuracy" not in fields


def KnownLengthGenerationResultFields():
    from dataclasses import fields

    from src.evaluation.generation import (
        KnownLengthGenerationResult,
    )

    return tuple(field.name for field in fields(KnownLengthGenerationResult))


def describe_swpc_known_length_generation() -> None:

    def context_oracle_model() -> None:

        def it_generates_a_valid_swpc_expression() -> None:
            vocabulary = ModelVocabulary(
                domain=DomainKind.SWPC,
                content_tokens=(
                    "Pf",
                    "Ok",
                ),
            )

            encoded = vocabulary.encode(
                (
                    "TB",
                    "/",
                    "<",
                    "Pf",
                    ",",
                    "Ok",
                    ">",
                    "END",
                )
            )

            target = torch.tensor(
                [
                    encoded
                ]
                * 8,
                dtype=torch.long,
            )

            attention_mask = (
                torch.ones_like(
                    target,
                    dtype=torch.bool,
                )
            )

            sampler = MaskReverseSampler(
                schedule=(
                    LinearMaskSchedule()
                ),
                vocab_size=len(
                    vocabulary
                ),
                candidate_ids=(
                    clean_candidate_ids(
                        vocabulary
                    )
                ),
                mask_id=(
                    vocabulary.mask_id
                ),
                pad_id=(
                    vocabulary.pad_id
                ),
            )

            result = (
                evaluate_known_length_generation(
                    model=OracleModel(
                        target=target,
                        vocab_size=len(
                            vocabulary
                        ),
                    ),
                    attention_mask=(
                        attention_mask
                    ),
                    vocabulary=(
                        vocabulary
                    ),
                    sampler=sampler,
                    config=(
                        KnownLengthGenerationConfig(
                            steps=50,
                            seed=42,
                        )
                    ),
                )
            )

            assert (
                result.sample_count
                == 8
            )

            assert (
                result.valid_count
                == 8
            )

            assert (
                result.structural_validity
                == 1.0
            )

            # Compatibility field: SWPC currently has
            # no narrower canonical subset.
            assert (
                result.canonical_valid_count
                == 8
            )

            assert (
                result.operator_counts
                == (
                    (
                        "TB",
                        8,
                    ),
                )
            )
