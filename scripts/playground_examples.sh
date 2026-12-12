#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."

SWWC="saved_runs/protocol-v22-001/last.pt"
SWPC="saved_runs/swpc-protocol/last.pt"
JOINT="saved_runs/swpc-swwc-protocol-001/best_loss.pt"

complete() {
    local checkpoint="$1"
    local gold="$2"
    local masked="$3"

    echo
    echo "GOLD: $gold"
    echo "MASKED: $masked"

    python -m scripts.infer "$checkpoint" \
        complete "$masked" \
        --t auto \
        --strategy argmax \
        --top-k 5 \
        --seed 42
}

generate() {
    local checkpoint="$1"
    local length="$2"

    echo
    echo "GENERATE LENGTH=$length"

    python -m scripts.infer "$checkpoint" \
        generate \
        --length "$length" \
        --samples 5 \
        --steps 50 \
        --seed 42 \
        --trace \
        --trace-every 10
}

# =========================================
# SWWC — MASKED COMPLETION
# =========================================

echo "========================================="
echo "SWWC — COMPLETION"
echo "========================================="

complete "$SWWC" \
    'VO / < 希 , 望 > END' \
    'VO / < 希 , MASK > END'

complete "$SWWC" \
    'CO-SYN / < 卫 , 生 > END' \
    'MASK / < 卫 , 生 > END'

complete "$SWWC" \
    'PRE / < 第 , 一 > END' \
    'PRE / < MASK , MASK > END'

complete "$SWWC" \
    'LEX [ MH / < 否 , 则 > ] END' \
    'LEX MASK MH / < 否 , 则 > MASK END'

complete "$SWWC" \
    'SUF / < 妻 , 子 > END' \
    'MASK MASK < 妻 , MASK > END'

# =========================================
# SWPC — MASKED COMPLETION
# =========================================

echo "========================================="
echo "SWPC — COMPLETION"
echo "========================================="

complete "$SWPC" \
    'LR / < Wd , Vt > END' \
    'LR / < Wd , MASK > END'

complete "$SWPC" \
    'TB / < Ov , Wt > END' \
    'MASK / < Ov , Wt > END'

complete "$SWPC" \
    'LR / < Wd , Jg > END' \
    'LR / < MASK , MASK > END'

complete "$SWPC" \
    'TB / < Wz , LR / < Wz , Wz > > END' \
    'TB / < Wz , MASK / < Wz , Wz > > END'

complete "$SWPC" \
    'LR / < Wd , Rl > END' \
    'LR MASK MASK Wd , Rl MASK END'

# =========================================
# SWPC-SWWC — MASKED COMPLETION
# =========================================

echo "========================================="
echo "SWPC-SWWC — COMPLETION"
echo "========================================="

complete "$JOINT" \
    'LR / < Wd , Bn > END' \
    'LR / < Wd , MASK > END'

complete "$JOINT" \
    'SUF / < Wv , Pp > END' \
    'MASK / < Wv , Pp > END'

complete "$JOINT" \
    'PRE / < TB / < Tp↓ , Uk > , Gz > END' \
    'PRE / < TB / < Tp↓ , MASK > , Gz > END'

complete "$JOINT" \
    'SUF / < TB ‡ < Gv , Vv > , Bb > END' \
    'SUF / < MASK ‡ < Gv , Vv > , Bb > END'

complete "$JOINT" \
    'LEX [ MH-ADV / < Pp , MSEQ / < LR / < Ry , Sr > , Cz > > ] END' \
    'LEX [ MH-ADV / < Pp , MASK / < LR / < Ry , Sr > , Cz > > ] END'

# =========================================
# SWWC — GENERATION
# =========================================

echo "========================================="
echo "SWWC — GENERATION"
echo "========================================="

for length in 2 8 11; do
    generate "$SWWC" "$length"
done

# =========================================
# SWPC — GENERATION
# =========================================

echo "========================================="
echo "SWPC — GENERATION"
echo "========================================="

for length in 2 8 14 20; do
    generate "$SWPC" "$length"
done

# =========================================
# SWPC-SWWC — GENERATION
# =========================================

echo "========================================="
echo "SWPC-SWWC — GENERATION"
echo "========================================="

for length in 8 14 20 26; do
    generate "$JOINT" "$length"
done

echo
echo "PLAYGROUND EXAMPLES FINISHED"
