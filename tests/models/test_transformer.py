import pytest
import torch
from torch import nn

from src.encoding.depths import (
    UNKNOWN_DEPTH_ID,
)
from src.models.transformer import (
    ScoreTransformer,
    TransformerConfig,
    TransformerError,
    count_trainable_parameters,
)


def make_config() -> TransformerConfig:
    return TransformerConfig(
        vocab_size=20,
        pad_id=0,
        max_len=8,
        d_model=32,
        n_heads=4,
        n_layers=2,
        ff_dim=64,
        dropout=0.0,
    )


def describe_score_transformer() -> None:

    def context_forward_pass() -> None:

        def it_returns_one_log_score_per_vocabulary_item() -> None:
            model = ScoreTransformer(
                make_config()
            )

            x_t = torch.tensor(
                [
                    [5, 6, 1, 2, 0],
                    [7, 1, 8, 2, 0],
                ],
                dtype=torch.long,
            )

            output = model(
                x_t,
                torch.tensor(
                    [0.3, 0.7]
                ),
            )

            assert output.shape == (
                2,
                5,
                20,
            )

            assert torch.all(
                torch.isfinite(output)
            )

        def it_supports_scalar_time() -> None:
            model = ScoreTransformer(
                make_config()
            )

            x_t = torch.tensor(
                [
                    [5, 6, 2],
                    [7, 8, 2],
                ],
                dtype=torch.long,
            )

            output = model(
                x_t,
                torch.tensor(0.5),
            )

            assert output.shape == (
                2,
                3,
                20,
            )

        def it_treats_scalar_and_expanded_time_equally() -> None:
            model = ScoreTransformer(
                make_config()
            )
            model.eval()

            x_t = torch.tensor(
                [
                    [5, 6, 2],
                    [7, 8, 2],
                ],
                dtype=torch.long,
            )

            scalar = model(
                x_t,
                torch.tensor(0.5),
            )

            batched = model(
                x_t,
                torch.tensor(
                    [0.5, 0.5]
                ),
            )

            torch.testing.assert_close(
                scalar,
                batched,
            )

    def context_score_parameterization() -> None:

        def it_has_no_softmax_or_softplus_output_layer() -> None:
            model = ScoreTransformer(
                make_config()
            )

            forbidden = (
                nn.Softmax,
                nn.LogSoftmax,
                nn.Softplus,
            )

            assert not any(
                isinstance(module, forbidden)
                for module in model.modules()
            )

        def it_has_structural_depth_parameters() -> None:
            model = ScoreTransformer(
                make_config()
            )

            assert any(
                "depth_embedding"
                in name
                for name, _
                in model.named_parameters()
            )

        def it_defaults_to_unknown_depth() -> None:
            model = ScoreTransformer(
                make_config()
            )

            model.eval()

            x_t = torch.tensor(
                [
                    [5, 6, 2],
                ],
                dtype=torch.long,
            )

            implicit = model(
                x_t,
                torch.tensor(0.5),
            )

            explicit = model(
                x_t,
                torch.tensor(0.5),
                torch.full_like(
                    x_t,
                    UNKNOWN_DEPTH_ID,
                ),
            )

            torch.testing.assert_close(
                implicit,
                explicit,
            )

        def it_accepts_known_depths() -> None:
            model = ScoreTransformer(
                make_config()
            )

            x_t = torch.tensor(
                [
                    [5, 6, 2],
                ],
                dtype=torch.long,
            )

            depths = torch.tensor(
                [
                    [0, 1, 0],
                ],
                dtype=torch.long,
            )

            output = model(
                x_t,
                torch.tensor(0.5),
                depths,
            )

            assert output.shape == (
                1,
                3,
                20,
            )

    def context_parameter_count() -> None:

        def it_has_trainable_parameters() -> None:
            model = ScoreTransformer(
                make_config()
            )

            assert (
                count_trainable_parameters(
                    model
                )
                > 0
            )

    def context_invalid_input() -> None:

        def it_rejects_sequences_longer_than_max_len() -> None:
            model = ScoreTransformer(
                make_config()
            )

            x_t = torch.ones(
                1,
                9,
                dtype=torch.long,
            )

            with pytest.raises(
                TransformerError
            ):
                model(
                    x_t,
                    torch.tensor(0.5),
                )

        def it_rejects_invalid_token_ids() -> None:
            model = ScoreTransformer(
                make_config()
            )

            x_t = torch.tensor(
                [
                    [5, 20, 2],
                ],
                dtype=torch.long,
            )

            with pytest.raises(
                TransformerError
            ):
                model(
                    x_t,
                    torch.tensor(0.5),
                )

        def it_rejects_wrong_time_batch_size() -> None:
            model = ScoreTransformer(
                make_config()
            )

            x_t = torch.tensor(
                [
                    [5, 6, 2],
                    [7, 8, 2],
                ],
                dtype=torch.long,
            )

            with pytest.raises(
                TransformerError
            ):
                model(
                    x_t,
                    torch.tensor(
                        [0.2, 0.4, 0.6]
                    ),
                )

    def context_configuration() -> None:

        def it_requires_heads_to_divide_model_dimension() -> None:
            with pytest.raises(
                TransformerError
            ):
                TransformerConfig(
                    vocab_size=20,
                    pad_id=0,
                    max_len=8,
                    d_model=30,
                    n_heads=8,
                    n_layers=2,
                    ff_dim=64,
                )
