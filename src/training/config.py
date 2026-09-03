import math
import tomllib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.models.transformer import TransformerConfig
from src.training.steps import EvaluationNoiseConfig
from src.training.trainer import TrainerConfig


class ExperimentConfigError(ValueError):
    pass


@dataclass(frozen=True)
class DataConfig:
    train_path: Path
    valid_path: Path
    test_path: Path
    vocabulary_scope: str

    def __post_init__(self) -> None:
        if self.vocabulary_scope != "corpus":
            raise ExperimentConfigError(
                "only vocabulary_scope='corpus' is supported "
                "by the current strict training pipeline"
            )


@dataclass(frozen=True)
class ModelArchitectureConfig:
    max_len: int
    d_model: int
    n_heads: int
    n_layers: int
    ff_dim: int
    dropout: float
    time_scale: float

    def build(
        self,
        *,
        vocab_size: int,
        pad_id: int,
    ) -> TransformerConfig:
        return TransformerConfig(
            vocab_size=vocab_size,
            pad_id=pad_id,
            max_len=self.max_len,
            d_model=self.d_model,
            n_heads=self.n_heads,
            n_layers=self.n_layers,
            ff_dim=self.ff_dim,
            dropout=self.dropout,
            time_scale=self.time_scale,
        )


@dataclass(frozen=True)
class OptimizerConfig:
    learning_rate: float
    weight_decay: float

    def __post_init__(self) -> None:
        for name, value in (
            ("learning_rate", self.learning_rate),
            ("weight_decay", self.weight_decay),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ExperimentConfigError(
                    f"{name} must be finite and non-negative"
                )

        if self.learning_rate == 0:
            raise ExperimentConfigError(
                "learning_rate must be positive"
            )


@dataclass(frozen=True)
class CheckpointConfig:
    generation_interval: int
    generation_steps: int
    generation_batch_size: int

    def __post_init__(self) -> None:
        for name, value in (
            (
                "generation_interval",
                self.generation_interval,
            ),
            (
                "generation_steps",
                self.generation_steps,
            ),
            (
                "generation_batch_size",
                self.generation_batch_size,
            ),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value <= 0
            ):
                raise ExperimentConfigError(
                    f"{name} must be a positive integer"
                )


@dataclass(frozen=True)
class RunConfig:
    directory: Path
    seed: int
    device: str

    def __post_init__(self) -> None:
        if (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
            or self.seed < 0
        ):
            raise ExperimentConfigError(
                "run seed must be a non-negative integer"
            )

        if self.device not in (
            "auto",
            "cpu",
            "cuda",
        ):
            raise ExperimentConfigError(
                "device must be 'auto', 'cpu', or 'cuda'"
            )


@dataclass(frozen=True)
class ExperimentConfig:
    data: DataConfig
    model: ModelArchitectureConfig
    trainer: TrainerConfig
    optimizer: OptimizerConfig
    checkpoint: CheckpointConfig
    evaluation: EvaluationNoiseConfig
    time_epsilon: float
    run: RunConfig


def load_experiment_config(
    path: str | Path,
) -> ExperimentConfig:
    path = Path(path)

    with path.open("rb") as file:
        data = tomllib.load(file)

    _expect_keys(
        data,
        {
            "data",
            "model",
            "training",
            "optimizer",
            "diffusion",
            "checkpoint",
            "evaluation",
            "run",
        },
        "root",
    )

    data_section = _section(
        data,
        "data",
    )

    model_section = _section(
        data,
        "model",
    )

    training_section = _section(
        data,
        "training",
    )

    optimizer_section = _section(
        data,
        "optimizer",
    )

    diffusion_section = _section(
        data,
        "diffusion",
    )

    checkpoint_section = _section(
        data,
        "checkpoint",
    )

    evaluation_section = _section(
        data,
        "evaluation",
    )

    run_section = _section(
        data,
        "run",
    )

    _expect_keys(
        data_section,
        {
            "train_path",
            "valid_path",
            "test_path",
            "vocabulary_scope",
        },
        "data",
    )

    _expect_keys(
        model_section,
        {
            "max_len",
            "d_model",
            "n_heads",
            "n_layers",
            "ff_dim",
            "dropout",
            "time_scale",
        },
        "model",
    )

    _expect_keys(
        training_section,
        {
            "epochs",
            "batch_size",
            "shuffle_seed",
            "noise_seed",
            "max_grad_norm",
        },
        "training",
    )

    _expect_keys(
        optimizer_section,
        {
            "learning_rate",
            "weight_decay",
        },
        "optimizer",
    )

    _expect_keys(
        diffusion_section,
        {
            "epsilon",
        },
        "diffusion",
    )

    _expect_keys(
        checkpoint_section,
        {
            "generation_interval",
            "generation_steps",
            "generation_batch_size",
        },
        "checkpoint",
    )

    _expect_keys(
        evaluation_section,
        {
            "times",
            "seed",
        },
        "evaluation",
    )

    _expect_keys(
        run_section,
        {
            "directory",
            "seed",
            "device",
        },
        "run",
    )

    model = ModelArchitectureConfig(
        max_len=model_section[
            "max_len"
        ],
        d_model=model_section[
            "d_model"
        ],
        n_heads=model_section[
            "n_heads"
        ],
        n_layers=model_section[
            "n_layers"
        ],
        ff_dim=model_section[
            "ff_dim"
        ],
        dropout=model_section[
            "dropout"
        ],
        time_scale=model_section[
            "time_scale"
        ],
    )

    trainer = TrainerConfig(
        epochs=training_section[
            "epochs"
        ],
        batch_size=training_section[
            "batch_size"
        ],
        max_len=model.max_len,
        shuffle_seed=training_section[
            "shuffle_seed"
        ],
        noise_seed=training_section[
            "noise_seed"
        ],
        max_grad_norm=training_section[
            "max_grad_norm"
        ],
    )

    epsilon = diffusion_section[
        "epsilon"
    ]

    if (
        isinstance(epsilon, bool)
        or not isinstance(
            epsilon,
            (int, float),
        )
        or not math.isfinite(
            epsilon
        )
        or not 0 < epsilon < 0.5
    ):
        raise ExperimentConfigError(
            "diffusion epsilon must satisfy "
            "0 < epsilon < 0.5"
        )

    return ExperimentConfig(
        data=DataConfig(
            train_path=Path(
                data_section[
                    "train_path"
                ]
            ),
            valid_path=Path(
                data_section[
                    "valid_path"
                ]
            ),
            test_path=Path(
                data_section[
                    "test_path"
                ]
            ),
            vocabulary_scope=(
                data_section[
                    "vocabulary_scope"
                ]
            ),
        ),
        model=model,
        trainer=trainer,
        optimizer=OptimizerConfig(
            learning_rate=(
                optimizer_section[
                    "learning_rate"
                ]
            ),
            weight_decay=(
                optimizer_section[
                    "weight_decay"
                ]
            ),
        ),
        checkpoint=CheckpointConfig(
            generation_interval=(
                checkpoint_section[
                    "generation_interval"
                ]
            ),
            generation_steps=(
                checkpoint_section[
                    "generation_steps"
                ]
            ),
            generation_batch_size=(
                checkpoint_section[
                    "generation_batch_size"
                ]
            ),
        ),
        evaluation=EvaluationNoiseConfig(
            times=tuple(
                evaluation_section[
                    "times"
                ]
            ),
            seed=evaluation_section[
                "seed"
            ],
        ),
        time_epsilon=float(
            epsilon
        ),
        run=RunConfig(
            directory=Path(
                run_section[
                    "directory"
                ]
            ),
            seed=run_section[
                "seed"
            ],
            device=run_section[
                "device"
            ],
        ),
    )


def _section(
    data: dict[str, Any],
    name: str,
) -> dict[str, Any]:
    value = data.get(
        name
    )

    if not isinstance(
        value,
        dict,
    ):
        raise ExperimentConfigError(
            f"{name!r} must be a TOML table"
        )

    return value


def _expect_keys(
    data: dict[str, Any],
    expected: set[str],
    section: str,
) -> None:
    actual = set(
        data
    )

    missing = expected - actual
    extra = actual - expected

    if missing:
        raise ExperimentConfigError(
            f"{section} is missing keys: "
            f"{sorted(missing)!r}"
        )

    if extra:
        raise ExperimentConfigError(
            f"{section} has unknown keys: "
            f"{sorted(extra)!r}"
        )
