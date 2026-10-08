from pathlib import Path

import pytest

from src.domain import DomainKind
from src.training.config import (
    ExperimentConfigError,
    load_experiment_config,
)


ROOT = Path(
    __file__
).resolve().parents[2]

DEV_CONFIG = (
    ROOT
    / "configs"
    / "dev.toml"
)


def _swpc_text() -> str:
    text = DEV_CONFIG.read_text(
        encoding="utf-8",
    )

    text = text.replace(
        'domain = "swwc"',
        'domain = "swpc"',
        1,
    )

    text = text.replace(
        'vocabulary_scope = "corpus"',
        (
            'vocabulary_scope = "corpus"\n'
            'primitive_matrix_path = '
            '"data/swpc/primitive_matrix.csv"'
        ),
        1,
    )

    return text


def describe_experiment_config() -> None:

    def context_dev_config() -> None:

        def it_loads_the_project_configuration() -> None:
            config = load_experiment_config(
                DEV_CONFIG
            )

            assert (
                config.domain
                is DomainKind.SWWC
            )

            assert (
                config.data.vocabulary_scope
                == "corpus"
            )

            assert (
                config.data.primitive_matrix_path
                is None
            )

            assert (
                config.model.max_len
                == 30
            )

            assert (
                config.trainer.max_len
                == 30
            )

            assert (
                config.trainer.epochs
                == 3
            )

            assert (
                config.evaluation.times
                == (
                    0.2,
                    0.5,
                    0.8,
                )
            )

            assert (
                config.checkpoint.generation_interval
                == 1
            )

            assert (
                config.checkpoint.generation_steps
                == 50
            )

            assert (
                config.checkpoint.generation_batch_size
                == 64
            )

    def context_domain() -> None:

        def it_accepts_swpc_with_a_primitive_matrix(
            tmp_path: Path,
        ) -> None:
            path = (
                tmp_path
                / "swpc.toml"
            )

            path.write_text(
                _swpc_text(),
                encoding="utf-8",
            )

            config = (
                load_experiment_config(
                    path
                )
            )

            assert (
                config.domain
                is DomainKind.SWPC
            )

            assert (
                config.data.primitive_matrix_path
                == Path(
                    "data/swpc/"
                    "primitive_matrix.csv"
                )
            )

        def it_requires_the_swpc_primitive_matrix(
            tmp_path: Path,
        ) -> None:
            text = DEV_CONFIG.read_text(
                encoding="utf-8",
            )

            text = text.replace(
                'domain = "swwc"',
                'domain = "swpc"',
                1,
            )

            path = (
                tmp_path
                / "missing-matrix.toml"
            )

            path.write_text(
                text,
                encoding="utf-8",
            )

            with pytest.raises(
                ExperimentConfigError,
                match="missing keys",
            ):
                load_experiment_config(
                    path
                )

        def it_rejects_an_unknown_domain(
            tmp_path: Path,
        ) -> None:
            text = DEV_CONFIG.read_text(
                encoding="utf-8",
            )

            text = text.replace(
                'domain = "swwc"',
                'domain = "unknown"',
                1,
            )

            path = (
                tmp_path
                / "unknown.toml"
            )

            path.write_text(
                text,
                encoding="utf-8",
            )

            with pytest.raises(
                ExperimentConfigError,
                match=(
                    "domain must be "
                    "'swwc' or 'swpc'"
                ),
            ):
                load_experiment_config(
                    path
                )

        def it_accepts_legacy_swwc_when_explicitly_allowed(
            tmp_path: Path,
        ) -> None:
            text = DEV_CONFIG.read_text(
                encoding="utf-8",
            )

            text = text.replace(
                'domain = "swwc"\n\n',
                "",
                1,
            )

            path = (
                tmp_path
                / "legacy-swwc.toml"
            )

            path.write_text(
                text,
                encoding="utf-8",
            )

            config = load_experiment_config(
                path,
                allow_legacy_swwc=True,
            )

            assert (
                config.domain
                is DomainKind.SWWC
            )

            assert (
                config.data.primitive_matrix_path
                is None
            )

        def it_requires_an_explicit_domain(
            tmp_path: Path,
        ) -> None:
            text = DEV_CONFIG.read_text(
                encoding="utf-8",
            )

            text = text.replace(
                'domain = "swwc"\n\n',
                "",
                1,
            )

            path = (
                tmp_path
                / "missing-domain.toml"
            )

            path.write_text(
                text,
                encoding="utf-8",
            )

            with pytest.raises(
                ExperimentConfigError,
                match="missing keys",
            ):
                load_experiment_config(
                    path
                )
