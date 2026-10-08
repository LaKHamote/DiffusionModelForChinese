from pathlib import Path

import torch

from src.domain import DomainKind
from src.encoding.fingerprint import (
    vocabulary_fingerprint,
)
from src.encoding.vocabulary import (
    ModelVocabulary,
)
from src.models.transformer import (
    ScoreTransformer,
    TransformerConfig,
)
from src.training.checkpoint import (
    checkpoint_vocabulary,
    load_checkpoint,
    save_checkpoint,
)
from src.training.steps import (
    EvaluationNoiseConfig,
)
from src.training.trainer import (
    EpochMetrics,
    TrainerConfig,
    TrainingHistory,
)


def _history() -> TrainingHistory:
    epoch = EpochMetrics(
        epoch=1,
        train_loss=1.0,
        valid_loss=1.0,
        train_masked_fraction=0.5,
        valid_masked_fraction=0.5,
        valid_losses_by_time=(
            (
                0.5,
                1.0,
            ),
        ),
        learning_rate=1e-3,
    )

    return TrainingHistory(
        epochs=(
            epoch,
        ),
        best_epoch=1,
        best_valid_loss=1.0,
    )


def _save(
    path: Path,
    vocabulary: ModelVocabulary,
) -> TransformerConfig:
    model_config = TransformerConfig(
        vocab_size=len(
            vocabulary
        ),
        pad_id=vocabulary.pad_id,
        max_len=10,
        d_model=32,
        n_heads=4,
        n_layers=1,
        ff_dim=64,
        dropout=0.0,
    )

    model = ScoreTransformer(
        model_config
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=1e-3,
    )

    noise_generator = (
        torch.Generator()
    )

    noise_generator.manual_seed(
        123
    )

    save_checkpoint(
        path,
        model=model,
        optimizer=optimizer,
        scheduler=None,
        vocabulary=vocabulary,
        history=_history(),
        model_config=model_config,
        trainer_config=TrainerConfig(
            epochs=10,
            batch_size=2,
            max_len=10,
        ),
        evaluation_config=(
            EvaluationNoiseConfig()
        ),
        time_epsilon=0.1,
        noise_generator=noise_generator,
    )

    return model_config


def describe_domain_aware_checkpoint() -> None:

    def context_swpc_vocabulary() -> None:

        def it_reconstructs_domain_and_token_space(
            tmp_path: Path,
        ) -> None:
            path = (
                tmp_path
                / "swpc.pt"
            )

            vocabulary = ModelVocabulary(
                domain=DomainKind.SWPC,
                content_tokens=(
                    "Aa",
                    "Tp↓",
                    "Cc_4",
                ),
            )

            _save(
                path,
                vocabulary,
            )

            reconstructed = (
                checkpoint_vocabulary(
                    path
                )
            )

            assert (
                reconstructed.domain
                is DomainKind.SWPC
            )

            assert (
                reconstructed.content_tokens
                == vocabulary.content_tokens
            )

            assert (
                reconstructed.operators
                == vocabulary.operators
            )

            assert (
                reconstructed.direction_markers
                == vocabulary.direction_markers
            )

            assert (
                reconstructed.delimiters
                == vocabulary.delimiters
            )

            assert (
                reconstructed.tokens
                == vocabulary.tokens
            )

            assert (
                vocabulary_fingerprint(
                    reconstructed
                )
                == vocabulary_fingerprint(
                    vocabulary
                )
            )

        def it_loads_with_the_matching_swpc_vocabulary(
            tmp_path: Path,
        ) -> None:
            path = (
                tmp_path
                / "swpc.pt"
            )

            vocabulary = ModelVocabulary(
                domain=DomainKind.SWPC,
                content_tokens=(
                    "Aa",
                    "Bb",
                ),
            )

            model_config = _save(
                path,
                vocabulary,
            )

            model = ScoreTransformer(
                model_config
            )

            loaded = load_checkpoint(
                path,
                model=model,
                vocabulary=vocabulary,
                restore_rng=False,
            )

            assert (
                loaded.epoch
                == 1
            )

    def context_legacy_swwc_checkpoint() -> None:

        def it_reconstructs_a_checkpoint_without_domain_metadata(
            tmp_path: Path,
        ) -> None:
            path = (
                tmp_path
                / "legacy.pt"
            )

            vocabulary = ModelVocabulary(
                morphemes=(
                    "计",
                    "算",
                )
            )

            _save(
                path,
                vocabulary,
            )

            payload = torch.load(
                path,
                map_location="cpu",
                weights_only=False,
            )

            vocabulary_data = (
                payload["vocabulary"]
            )

            vocabulary_data.pop(
                "domain"
            )

            vocabulary_data.pop(
                "direction_markers"
            )

            vocabulary_data.pop(
                "delimiters"
            )

            vocabulary_data.pop(
                "content_tokens"
            )

            torch.save(
                payload,
                path,
            )

            reconstructed = (
                checkpoint_vocabulary(
                    path
                )
            )

            assert (
                reconstructed.domain
                is DomainKind.SWWC
            )

            assert (
                reconstructed.morphemes
                == vocabulary.morphemes
            )

            assert (
                reconstructed.tokens
                == vocabulary.tokens
            )

            assert (
                vocabulary_fingerprint(
                    reconstructed
                )
                == vocabulary_fingerprint(
                    vocabulary
                )
            )
