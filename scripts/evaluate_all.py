"""Copy selected runs and evaluate all checkpoints and splits."""

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


RUNS = (
    "protocol-v22-001",
    "swwc-2x",
    "swwc-4x",
    "swpc-protocol",
    "swpc-2x",
    "swpc-4x",
    "swpc-swwc-protocol-001",
    "swpc-swwc-2x",
    "swpc-swwc-4x",
)

CHECKPOINTS = ("last", "best_loss", "best_sv")
SPLITS = ("valid", "test")

ROOT = Path(__file__).resolve().parent.parent
SOURCE_ROOT = ROOT / "runs"
SAVED_ROOT = ROOT / "saved_runs"


def copy_run(name: str) -> Path | None:
    """Copy a run once, preserving the original."""
    target = SAVED_ROOT / name

    if target.is_dir():
        print(f"[COPY] Reusing saved_runs/{name}", flush=True)
        return target

    if target.exists():
        print(f"[ERROR] Invalid destination: {target}", flush=True)
        return None

    source = SOURCE_ROOT / name

    if not source.is_dir():
        print(f"[ERROR] Missing runs/{name}", flush=True)
        return None

    SAVED_ROOT.mkdir(parents=True, exist_ok=True)

    staging_root = Path(
        tempfile.mkdtemp(
            prefix=f".{name}.copy-",
            dir=SAVED_ROOT,
        )
    )

    try:
        staged = staging_root / name
        shutil.copytree(source, staged)
        staged.rename(target)

        print(
            f"[COPY] runs/{name} -> saved_runs/{name}",
            flush=True,
        )
        return target

    except (OSError, shutil.Error) as exc:
        print(f"[ERROR] Copy failed: {exc}", flush=True)
        return None

    finally:
        shutil.rmtree(staging_root, ignore_errors=True)


def job_command(
    run_name: str,
    weight: str,
    split: str,
    args: argparse.Namespace,
) -> list[str]:

    run = Path("saved_runs") / run_name

    command = [
        sys.executable,
        "-m",
        "scripts.evaluate",
        str(run / f"{weight}.pt"),
        "--config",
        str(run / "config.toml"),
        "--split",
        split,
        "--examples",
        str(args.examples),
    ]

    if args.device is not None:
        command.extend(("--device", args.device))

    if args.batch_size is not None:
        command.extend((
            "--batch-size",
            str(args.batch_size),
        ))

    return command


def evaluate(
    run_name: str,
    weight: str,
    split: str,
    args: argparse.Namespace,
) -> str:

    run_path = SAVED_ROOT / run_name

    destination = (
        run_path / "evals" / split / f"{weight}.txt"
    )

    error_log = destination.with_name(
        f"{weight}.error.txt"
    )

    checkpoint = run_path / f"{weight}.pt"
    config = run_path / "config.toml"

    if (
        destination.is_file()
        and destination.stat().st_size > 0
        and not args.force
    ):
        print(f"[SKIP] {destination.relative_to(ROOT)}", flush=True)
        return "skipped"

    if not checkpoint.is_file() or not config.is_file():
        missing = [
            str(path.relative_to(ROOT))
            for path in (checkpoint, config)
            if not path.is_file()
        ]

        destination.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        error_log.write_text(
            "Missing required file(s):\n"
            + "\n".join(missing)
            + "\n",
            encoding="utf-8",
        )

        print(f"[ERROR] Missing: {', '.join(missing)}", flush=True)
        return "failed"

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fd, temp_name = tempfile.mkstemp(
        prefix=f".{weight}.",
        suffix=".tmp",
        dir=destination.parent,
    )

    command = job_command(
        run_name,
        weight,
        split,
        args,
    )

    print(
        f"[EVAL] {run_name} | {weight} | {split}",
        flush=True,
    )

    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            result = subprocess.run(
                command,
                cwd=ROOT,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=False,
                text=True,
            )

        if result.returncode == 0:
            os.replace(temp_name, destination)
            error_log.unlink(missing_ok=True)

            print(
                f"[OK] {destination.relative_to(ROOT)}",
                flush=True,
            )
            return "success"

        with open(temp_name, "a", encoding="utf-8") as stream:
            stream.write(
                f"\n[EVALUATION FAILED: exit code {result.returncode}]\n"
            )
            stream.write(
                "Command: " + " ".join(command) + "\n"
            )

        os.replace(temp_name, error_log)

        print(
            f"[ERROR] {error_log.relative_to(ROOT)} "
            f"(exit {result.returncode})",
            flush=True,
        )
        return "failed"

    except OSError as exc:
        Path(temp_name).unlink(missing_ok=True)

        error_log.write_text(
            f"Could not start evaluation: {exc}\n",
            encoding="utf-8",
        )

        print(f"[ERROR] {exc}", flush=True)
        return "failed"

    finally:
        Path(temp_name).unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Copy and evaluate selected training runs."
    )

    parser.add_argument(
        "--runs",
        nargs="+",
        choices=RUNS,
        default=list(RUNS),
    )

    parser.add_argument(
        "--split",
        choices=("both", *SPLITS),
        default="both",
    )

    parser.add_argument(
        "--dry-run",
        action="store_true",
    )

    parser.add_argument(
        "--force",
        action="store_true",
    )

    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default=None,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--examples",
        type=int,
        default=0,
    )

    args = parser.parse_args()

    if args.batch_size is not None and args.batch_size <= 0:
        parser.error("--batch-size must be positive")

    if args.examples < 0:
        parser.error("--examples cannot be negative")

    splits = (
        SPLITS
        if args.split == "both"
        else (args.split,)
    )

    runs = list(dict.fromkeys(args.runs))

    total = (
        len(runs)
        * len(CHECKPOINTS)
        * len(splits)
    )

    print(
        f"Planned: {len(runs)} runs x "
        f"{len(CHECKPOINTS)} checkpoints x "
        f"{len(splits)} splits = "
        f"{total} evaluations",
        flush=True,
    )

    print(
        f"Source: {SOURCE_ROOT} | "
        f"Destination: {SAVED_ROOT}",
        flush=True,
    )

    if args.dry_run:
        for name in runs:
            source = SOURCE_ROOT / name
            target = SAVED_ROOT / name

            available = (
                target if target.is_dir()
                else source
            )

            if target.is_dir():
                status = "saved copy"
            elif source.is_dir():
                status = "source"
            else:
                status = "MISSING"

            print(f"\n[RUN] {name} ({status})")

            for weight in CHECKPOINTS:
                for split in splits:
                    output = (
                        target / "evals"
                        / split / f"{weight}.txt"
                    )

                    if (
                        output.is_file()
                        and output.stat().st_size > 0
                        and not args.force
                    ):
                        state = "DONE"
                    elif (
                        (available / f"{weight}.pt").is_file()
                        and (available / "config.toml").is_file()
                    ):
                        state = "READY"
                    else:
                        state = "MISSING FILE"

                    print(
                        f"  [{state}] "
                        f"{name}/{split}/{weight}.txt"
                    )

        return 0

    counts = {
        "success": 0,
        "skipped": 0,
        "failed": 0,
    }

    for name in runs:
        saved = copy_run(name)

        if saved is None:
            counts["failed"] += (
                len(CHECKPOINTS) * len(splits)
            )
            continue

        for weight in CHECKPOINTS:
            for split in splits:
                outcome = evaluate(
                    name,
                    weight,
                    split,
                    args,
                )

                counts[outcome] += 1

    print(
        "\nSUMMARY "
        + " ".join(
            f"{key}={count}"
            for key, count in counts.items()
        ),
        flush=True,
    )

    return 1 if counts["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
