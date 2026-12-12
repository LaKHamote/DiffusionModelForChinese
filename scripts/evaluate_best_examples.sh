#!/usr/bin/env bash
set -uo pipefail

cd "$(dirname "$0")/.." || exit 1

RUNS=(
    "protocol-v22-001"
    "swpc-protocol"
    "swpc-swwc-protocol-001"
)

WEIGHTS=(
    "last"
    "last"
    "best_loss"
)

SPLITS=("valid" "test")

EXAMPLES=10
ERRORS=0

for i in "${!RUNS[@]}"; do
    run="${RUNS[$i]}"
    weight="${WEIGHTS[$i]}"

    checkpoint="saved_runs/$run/$weight.pt"
    config="saved_runs/$run/config.toml"

    for split in "${SPLITS[@]}"; do
        output_dir="saved_runs/$run/evals/examples/$split"
        output="$output_dir/$weight.txt"
        temporary="$output.tmp"
        error_file="$output_dir/$weight.error.txt"

        mkdir -p "$output_dir"

        if [[ -s "$output" ]]; then
            echo "[SKIP] $output"
            continue
        fi

        echo "==================================="
        echo "RUN: $run"
        echo "CHECKPOINT: $weight.pt"
        echo "SPLIT: $split"
        echo "EXAMPLES: $EXAMPLES"
        echo "==================================="

        if python -u -m scripts.evaluate \
            "$checkpoint" \
            --config "$config" \
            --split "$split" \
            --examples "$EXAMPLES" \
            > "$temporary" 2>&1
        then
            mv "$temporary" "$output"
            rm -f "$error_file"
            echo "[OK] $output"
        else
            mv "$temporary" "$error_file"
            echo "[ERROR] $error_file"
            ERRORS=$((ERRORS + 1))
        fi
    done
done

echo "==================================="
echo "Finished. Errors: $ERRORS"
echo "==================================="

if (( ERRORS > 0 )); then
    exit 1
fi
