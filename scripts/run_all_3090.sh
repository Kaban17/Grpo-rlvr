#!/usr/bin/env bash
# End-to-end RTX 3090 (24 GB VRAM) experiment suite for grpo-rlvr (~3.5 hours total).
#
# Usage:
#   bash scripts/run_all_3090.sh
#
# Environment variables:
#   PYTHON               Python executable (default: python3)
#   SKIP_EXISTING        Skip steps whose output artifacts already exist (default: 1)
#   RL_BASE_MODEL        Custom starting checkpoint for Branch B (e.g. outputs/01_sft/merged)
#   AUTO_FALLBACK_TO_SFT If Base zero_std_fraction > 0.95 and RL_BASE_MODEL is unset,
#                        automatically start Branch B from outputs/01_sft/merged (default: 0)

set -euo pipefail

export PYTHONUNBUFFERED=1
export TOKENIZERS_PARALLELISM=false

PYTHON="${PYTHON:-python3}"
SKIP_EXISTING="${SKIP_EXISTING:-1}"
RL_BASE_MODEL="${RL_BASE_MODEL:-}"
AUTO_FALLBACK_TO_SFT="${AUTO_FALLBACK_TO_SFT:-0}"

should_skip() {
  local marker="$1"
  [[ "${SKIP_EXISTING}" == "1" && -e "${marker}" ]]
}

echo "=== [Step 0/12] Preparing Countdown train/val/val_fast splits ==="
if should_skip "data/countdown/train.jsonl"; then
  echo "[skip] data/countdown/train.jsonl already exists"
else
  "${PYTHON}" scripts/prepare_data.py --config configs/base.yaml
fi

echo "=== [Exp #0] Base model evaluation (1-shot + prefill) ==="
if should_skip "outputs/00_base_eval/eval/summary.json"; then
  echo "[skip] outputs/00_base_eval/eval/summary.json already exists"
else
  "${PYTHON}" scripts/evaluate.py --config configs/experiments/00_base_eval.yaml --split val
fi

echo "=== [Exp #1] Branch A: SFT + merge_and_unload() + val eval ==="
if should_skip "outputs/01_sft/eval/summary.json" && [[ -d "outputs/01_sft/merged" ]]; then
  echo "[skip] outputs/01_sft already completed"
else
  "${PYTHON}" scripts/train_sft.py --config configs/experiments/01_sft.yaml
fi

echo "=== [Exp #2a] Branch A: Rejection sampling DPO pairs from SFT-merged ==="
if should_skip "data/countdown/dpo_pairs.jsonl"; then
  echo "[skip] data/countdown/dpo_pairs.jsonl already exists"
else
  "${PYTHON}" scripts/build_dpo_pairs.py --config configs/experiments/02_dpo.yaml
fi

echo "=== [Exp #2b] Branch A: DPO training (pi_ref = SFT-merged) + val eval ==="
if should_skip "outputs/02_dpo/eval/summary.json"; then
  echo "[skip] outputs/02_dpo already completed"
else
  "${PYTHON}" scripts/train_dpo.py --config configs/experiments/02_dpo.yaml
fi

# Safety-valve check on Base zero_std_fraction before spending ~3h on Branch B (RLVR).
BASE_ZERO_STD="$("${PYTHON}" -c 'import json; d = json.load(open("outputs/00_base_eval/eval/summary.json")); print("{:.4f}".format(float(d.get("zero_std_fraction", 0.0))))')"
echo "[safety-valve] Base zero_std_fraction = ${BASE_ZERO_STD}"
if [[ -z "${RL_BASE_MODEL}" ]]; then
  IS_DEGENERATE="$("${PYTHON}" -c "print('1' if float('${BASE_ZERO_STD}') > 0.95 else '0')")"
  if [[ "${IS_DEGENERATE}" == "1" ]]; then
    if [[ "${AUTO_FALLBACK_TO_SFT}" == "1" ]]; then
      echo "[safety-valve] Base zero_std_fraction > 0.95 -> auto-switching Branch B to outputs/01_sft/merged"
      RL_BASE_MODEL="outputs/01_sft/merged"
    else
      echo "[safety-valve] ERROR: Base zero_std_fraction (${BASE_ZERO_STD}) > 0.95."
      echo "Re-run with RL_BASE_MODEL=outputs/01_sft/merged (or AUTO_FALLBACK_TO_SFT=1) to start Branch B from SFT-merged."
      exit 1
    fi
  fi
fi

RL_MODEL_ARGS=()
if [[ -n "${RL_BASE_MODEL}" ]]; then
  echo "[run_all_3090] Starting Branch B (RLVR) from custom base: ${RL_BASE_MODEL}"
  RL_MODEL_ARGS=(--model-path "${RL_BASE_MODEL}")
fi

run_grpo_exp() {
  local exp_id="$1"
  local title="$2"
  echo "=== ${title} ==="
  if should_skip "outputs/${exp_id}/eval/summary.json"; then
    echo "[skip] outputs/${exp_id} already completed"
  else
    "${PYTHON}" scripts/train_grpo.py \
      --config "configs/experiments/${exp_id}.yaml" \
      ${RL_MODEL_ARGS[@]+"${RL_MODEL_ARGS[@]}"}
  fi
}

run_grpo_exp "03_grpo_main" "[Exp #3] Branch B: GRPO main (beta=0.04, KL=k3, G=8, 150 steps)"
run_grpo_exp "04_grpo_beta0" "[Exp #4] Branch B: GRPO (beta=0.0, G=8, 150 steps)"
run_grpo_exp "05_dr_grpo_beta0" "[Exp #5] Branch B: Dr. GRPO main (beta=0.0, G=8, 150 steps)"
run_grpo_exp "06_dr_grpo_beta001" "[Exp #6] Branch B: Dr. GRPO (beta=0.01, KL=k3, G=8, 120 steps)"
run_grpo_exp "07_ablation_kl_k1" "[Exp #7] Ablation: KL estimator k1 (score-function stop_grad)"
run_grpo_exp "08_ablation_beta001" "[Exp #8] Ablation: beta=0.01"
run_grpo_exp "09_ablation_beta02" "[Exp #9] Ablation: beta=0.2"
run_grpo_exp "10_ablation_g4" "[Exp #10] Ablation: Group size G=4 (prompts_per_step=8)"
run_grpo_exp "11_ablation_g16" "[Exp #11] Ablation: Group size G=16 (prompts_per_step=2)"

echo "=== Generating summary plots and Markdown results table ==="
"${PYTHON}" scripts/plot_results.py \
  --outputs-dir outputs \
  --figures-dir assets/figures \
  --table-out assets/results_table.md

echo "=== All experiments and plots completed successfully! ==="
