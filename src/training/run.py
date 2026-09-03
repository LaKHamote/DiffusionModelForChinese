import json
import math
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

from src.training.trainer import TrainingHistory


class RunError(ValueError):
    pass


@dataclass(frozen=True)
class StructuralEvaluation:
    epoch: int
    sample_count: int
    valid_count: int
    valid_sv: float
    clipped_reveal_probabilities: int

    def __post_init__(self) -> None:
        if (
            isinstance(self.epoch, bool)
            or not isinstance(
                self.epoch,
                int,
            )
            or self.epoch <= 0
        ):
            raise RunError(
                "structural evaluation epoch "
                "must be positive"
            )

        if (
            isinstance(
                self.sample_count,
                bool,
            )
            or not isinstance(
                self.sample_count,
                int,
            )
            or self.sample_count <= 0
        ):
            raise RunError(
                "sample_count must be positive"
            )

        if (
            isinstance(
                self.valid_count,
                bool,
            )
            or not isinstance(
                self.valid_count,
                int,
            )
            or self.valid_count < 0
            or self.valid_count
            > self.sample_count
        ):
            raise RunError(
                "valid_count is invalid"
            )

        if (
            isinstance(
                self.valid_sv,
                bool,
            )
            or not isinstance(
                self.valid_sv,
                (int, float),
            )
            or not math.isfinite(
                self.valid_sv
            )
            or not 0 <= self.valid_sv <= 1
        ):
            raise RunError(
                "valid_sv must be in [0, 1]"
            )

        expected_sv = (
            self.valid_count
            / self.sample_count
        )

        if not math.isclose(
            self.valid_sv,
            expected_sv,
            rel_tol=1e-12,
            abs_tol=1e-12,
        ):
            raise RunError(
                "valid_sv is inconsistent "
                "with valid_count/sample_count"
            )

        if (
            isinstance(
                self.clipped_reveal_probabilities,
                bool,
            )
            or not isinstance(
                self.clipped_reveal_probabilities,
                int,
            )
            or self.clipped_reveal_probabilities < 0
        ):
            raise RunError(
                "clipped_reveal_probabilities "
                "cannot be negative"
            )


def prepare_run_directory(
    *,
    run_dir: str | Path,
    config_path: str | Path,
    resume: bool,
) -> Path:
    run_dir = Path(
        run_dir
    )

    config_path = Path(
        config_path
    )

    if resume:
        run_dir.mkdir(
            parents=True,
            exist_ok=True,
        )
    else:
        if (
            run_dir.exists()
            and any(
                run_dir.iterdir()
            )
        ):
            raise RunError(
                "run directory is not empty: "
                f"{run_dir}"
            )

        run_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

    snapshot = (
        run_dir
        / "config.toml"
    )

    if not snapshot.exists():
        shutil.copy2(
            config_path,
            snapshot,
        )

    return run_dir


def write_history(
    path: str | Path,
    history: TrainingHistory,
) -> None:
    path = Path(
        path
    )

    data = {
        "best_epoch": (
            history.best_epoch
        ),
        "best_valid_loss": (
            history.best_valid_loss
        ),
        "epochs": [
            asdict(
                epoch
            )
            for epoch
            in history.epochs
        ],
    }

    _write_json_atomic(
        path,
        data,
    )


def read_structural_history(
    path: str | Path,
) -> tuple[
    StructuralEvaluation,
    ...
]:
    path = Path(
        path
    )

    if not path.exists():
        return ()

    raw = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    if not isinstance(
        raw,
        list,
    ):
        raise RunError(
            "structural history must be a JSON list"
        )

    evaluations = []

    for index, item in enumerate(
        raw,
    ):
        if not isinstance(
            item,
            dict,
        ):
            raise RunError(
                "invalid structural history "
                f"entry at index {index}"
            )

        try:
            evaluation = StructuralEvaluation(
                epoch=item[
                    "epoch"
                ],
                sample_count=item[
                    "sample_count"
                ],
                valid_count=item[
                    "valid_count"
                ],
                valid_sv=item[
                    "valid_sv"
                ],
                clipped_reveal_probabilities=item[
                    "clipped_reveal_probabilities"
                ],
            )
        except (
            KeyError,
            TypeError,
            ValueError,
        ) as error:
            raise RunError(
                "invalid structural history "
                f"entry at index {index}"
            ) from error

        evaluations.append(
            evaluation
        )

    epochs = tuple(
        evaluation.epoch
        for evaluation
        in evaluations
    )

    if epochs != tuple(
        sorted(
            set(
                epochs
            )
        )
    ):
        raise RunError(
            "structural history epochs "
            "must be unique and increasing"
        )

    return tuple(
        evaluations
    )


def write_structural_history(
    path: str | Path,
    evaluations: Sequence[
        StructuralEvaluation
    ],
) -> None:
    epochs = tuple(
        evaluation.epoch
        for evaluation
        in evaluations
    )

    if epochs != tuple(
        sorted(
            set(
                epochs
            )
        )
    ):
        raise RunError(
            "structural history epochs "
            "must be unique and increasing"
        )

    _write_json_atomic(
        Path(path),
        [
            asdict(
                evaluation
            )
            for evaluation
            in evaluations
        ],
    )


def best_structural_evaluation(
    evaluations: Sequence[
        StructuralEvaluation
    ],
) -> StructuralEvaluation | None:
    if not evaluations:
        return None

    return max(
        evaluations,
        key=lambda evaluation: (
            evaluation.valid_sv,
            -evaluation.epoch,
        ),
    )


def _write_json_atomic(
    path: Path,
    data,
) -> None:
    temporary = path.with_name(
        f".{path.name}.tmp"
    )

    temporary.write_text(
        json.dumps(
            data,
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    temporary.replace(
        path
    )
