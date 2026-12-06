#!/usr/bin/env bash
# Reproduces every number in the final report (Section 4, Tables 1-4).
#
# Settings are chosen on tuning data only (the QASPER validation tune fold and
# the SciFact training claims), frozen, and applied once to the QASPER test
# split. Run from the repository root after the setup steps in README.md.
# Step 3 needs Ollama serving llama3.2.
#
#   bash experiments/run_final.sh
set -euo pipefail
PY=${PY:-"uv run python"}

echo "=== 1. Tuning (QASPER validation) and SciFact (tune on train, report on test)"
$PY scripts/build_cache.py --dataset qasper --split validation
$PY scripts/build_cache.py --dataset scifact
$PY scripts/run_eval.py --dataset qasper --split validation --scope paper --rerank --tag val
$PY scripts/run_eval.py --dataset qasper --split validation --scope global --rerank --tag val
$PY scripts/run_eval.py --dataset scifact --rerank --tag final
# Min-max vs z-score normalisation on the tuning folds (answer to the proposal feedback).
$PY scripts/run_eval.py --dataset qasper --split validation --scope paper --norm zscore --tag val_zscore
$PY scripts/run_eval.py --dataset scifact --norm zscore --tag zscore

# Settings chosen on the tune fold.
read -r A_PAPER N_PAPER < <($PY -c "import json; r = json.load(open('results/results_qasper_paper_val.json')); print(r['selected_alpha'], r['rerank']['selected_n'])")
read -r A_GLOBAL N_GLOBAL < <($PY -c "import json; r = json.load(open('results/results_qasper_global_val.json')); print(r['selected_alpha'], r['rerank']['selected_n'])")
echo "frozen settings: paper alpha=$A_PAPER n=$N_PAPER | global alpha=$A_GLOBAL n=$N_GLOBAL"

echo "=== 2. QASPER test split (all 416 papers), frozen settings"
/usr/bin/time -p $PY scripts/build_cache.py --dataset qasper --split test   # also times chunking and embedding (not in the tables)
$PY scripts/run_eval.py --dataset qasper --split test --scope paper --tune-frac 0 \
  --alpha "$A_PAPER" --rerank --rerank-n "$N_PAPER" --tag test
$PY scripts/run_eval.py --dataset qasper --split test --scope global --tune-frac 0 \
  --alpha "$A_GLOBAL" --rerank --rerank-n "$N_GLOBAL" --tag test

echo "=== 3. End-to-end QA on 200 QASPER test questions"
$PY scripts/run_qa.py --split test --tune-frac 0 --num-questions 200 \
  --alpha "$A_PAPER" --rerank-n "$N_PAPER" --tag test

echo "=== 4. Keep the result files the report cites (the per-query dumps are too large for git)"
mkdir -p experiments/final_results
cp results/results_qasper_paper_val.json results/results_qasper_global_val.json \
   results/results_qasper_paper_val_zscore.json results/results_scifact_global_zscore.json \
   results/results_qasper_paper_test.json results/results_qasper_global_test.json \
   results/results_scifact_global_final.json \
   results/qa_results_qasper_test.json results/qa_per_question_qasper_test.jsonl \
   experiments/final_results/
echo "DONE"
