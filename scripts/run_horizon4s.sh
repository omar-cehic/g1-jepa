#!/usr/bin/env bash
# 200 step (4 s) rollouts on the tuning split, then the test split: 21 training runs + train_mean per split, with
# the force readout on (eval_rollouts.py always fits it for mlp, transformer and jepa). Then one summary of both
# splits with scripts/horizon4s_summary.py.
# Same training runs as the 11/04 test run (~/run_test_split.sh, results/summaries/2026-11-04_16500*_test), except
# MLP JEPA lr 0.0003, which is left out.
# Writes only new dated folders: results/rollouts/<stamp>_..._h200_tuning and _h200_test,
# results/figures/<stamp>_horizon4s. Stops at the first failure.
# Run: bash scripts/run_horizon4s.sh 2>&1 | tee ~/run_horizon4s.log

set -euo pipefail

# Move to the repo root (the folder above scripts/), wherever the repo is. The Python environment from the
# README's Setup must already be active.
cd "$(dirname "${BASH_SOURCE[0]}")/.."

HORIZON=200

# The working tree must be clean, so every result records a commit that really produced it.
if [ -n "$(git status --porcelain)" ]; then
    echo "error: git status is not clean; commit or stash first:"
    git status --short
    exit 1
fi
echo "commit: $(git log -1 --oneline)"

# Training runs per label (the folders under results/train/).
T=results/train
MLP=(
    $T/2026-10-14_143647_mlp_w1024_lr0.001_s0
    $T/2026-10-14_144118_mlp_w1024_lr0.001_s1
    $T/2026-10-14_144624_mlp_w1024_lr0.001_s2
    $T/2026-10-14_145138_mlp_w1024_lr0.001_s3
    $T/2026-10-14_145654_mlp_w1024_lr0.001_s4
)
MLP_LR0003=(
    $T/2026-10-14_140205_mlp_w1024_lr0.003_s0
    $T/2026-10-14_185035_mlp_w1024_lr0.003_s1
    $T/2026-10-14_185723_mlp_w1024_lr0.003_s2
    $T/2026-10-14_185941_mlp_w1024_lr0.003_s3
    $T/2026-10-14_190300_mlp_w1024_lr0.003_s4
)
TRANSFORMER=(
    $T/2026-11-01_162810_mlp_w1024_lr0.001_tf_h10_s0
    $T/2026-11-02_170709_mlp_w1024_lr0.001_tf_h10_s1
    $T/2026-11-02_180510_mlp_w1024_lr0.001_tf_h10_s2
)
JEPA_BASELINE=(
    $T/2026-10-25_174542_jepa_d256_sw0.09_lr0.001_s0
    $T/2026-10-25_232325_jepa_d256_sw0.09_lr0.001_s1
    $T/2026-10-26_131158_jepa_d256_sw0.09_lr0.001_s2
    $T/2026-11-03_104900_jepa_d256_sw0.09_lr0.001_s3
    $T/2026-11-03_111054_jepa_d256_sw0.09_lr0.001_s4
)
JEPA_TRANSFORMER=(
    $T/2026-11-03_113237_jepa_d256_sw0.09_lr0.001_tf_h10_s0
    $T/2026-11-03_121433_jepa_d256_sw0.09_lr0.001_tf_h10_s1
    $T/2026-11-03_125633_jepa_d256_sw0.09_lr0.001_tf_h10_s2
)

# Run eval_rollouts.py with --horizon $HORIZON on split $SPLIT and set OUT to the folder it wrote (from its
# "wrote <folder>" line). Its output is shown as it runs (tee to stderr). Stops the script if it fails.
evaluate() {
    echo
    echo "=== eval_rollouts.py $* --split $SPLIT --horizon $HORIZON"
    local log
    log=$(python scripts/eval_rollouts.py "$@" --split "$SPLIT" --horizon "$HORIZON" | tee /dev/stderr) || {
        echo "error: eval_rollouts.py $* failed"; exit 1; }
    OUT=$(echo "$log" | sed -n 's|^wrote .*/\(results/rollouts/.*\)$|\1|p')
    if [[ "$OUT" != *_h${HORIZON}_${SPLIT} ]]; then
        echo "error: could not find the output folder of eval_rollouts.py $* --split $SPLIT"; exit 1
    fi
}

# Evaluate every run of one label; the output folders are added to the array named by the first argument.
evaluate_label() {
    local -n outs=$1   # name of the array that collects the output folders
    shift
    local model=$1
    shift
    for run_dir in "$@"; do
        evaluate --model "$model" --run_dir "$run_dir"
        outs+=("$OUT")
    done
}

# Each array collects the folders of both splits (the summary script groups them by split).
OUT_MLP=(); OUT_MLP_LR0003=(); OUT_TRANSFORMER=(); OUT_JEPA_BASELINE=(); OUT_JEPA_TRANSFORMER=(); OUT_TRAIN_MEAN=()
for SPLIT in tuning test; do
    evaluate_label OUT_MLP mlp "${MLP[@]}"
    evaluate_label OUT_MLP_LR0003 mlp "${MLP_LR0003[@]}"
    evaluate_label OUT_TRANSFORMER transformer "${TRANSFORMER[@]}"
    evaluate_label OUT_JEPA_BASELINE jepa "${JEPA_BASELINE[@]}"
    evaluate_label OUT_JEPA_TRANSFORMER jepa "${JEPA_TRANSFORMER[@]}"
    evaluate --model train_mean
    OUT_TRAIN_MEAN+=("$OUT")
done

# Tables, verdicts and figure (labels as in plot_report_figures.py DISPLAY_NAMES).
echo
python scripts/horizon4s_summary.py \
    --label mlp "${OUT_MLP[@]}" \
    --label mlp_lr0.003 "${OUT_MLP_LR0003[@]}" \
    --label transformer_world_model "${OUT_TRANSFORMER[@]}" \
    --label jepa_baseline "${OUT_JEPA_BASELINE[@]}" \
    --label jepa_transformer "${OUT_JEPA_TRANSFORMER[@]}" \
    --label train_mean "${OUT_TRAIN_MEAN[@]}"

echo
echo "done. rollout folders (tuning, then test):"
printf '  %s\n' "${OUT_MLP[@]}" "${OUT_MLP_LR0003[@]}" "${OUT_TRANSFORMER[@]}" "${OUT_JEPA_BASELINE[@]}" \
    "${OUT_JEPA_TRANSFORMER[@]}" "${OUT_TRAIN_MEAN[@]}"
