#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

GPU_ID="${GPU_ID:-0}"
: "${BERT_MODEL:?Set BERT_MODEL to your local chinese-macbert-base snapshot directory}"
SEED="${SEED:-42}"
RESOURCES="${RESOURCES:-../RESTRICTED}"
test -r "$BERT_MODEL/config.json" || { echo 'MacBERT snapshot not found' >&2; exit 1; }
for f in data/tcm_benchmark.csv rules/{llm_audited_rules,high_order_rules,path_rules,treatment_pair_rules,herb_pair_rules}.csv; do
  test -r "$RESOURCES/$f" || { echo "Missing authorized resource: $f" >&2; exit 1; }
done
STAMP="$(date +%Y%m%d_%H%M%S)"
OUTPUT_DIR="outputs/dinsr_enhanced_seed_${SEED}_${STAMP}"

mkdir -p "${OUTPUT_DIR}"

CUDA_VISIBLE_DEVICES="${GPU_ID}" PYTHONHASHSEED="${SEED}" python train.py \
  --seed "$SEED" \
  --data_path "$RESOURCES/data/tcm_benchmark.csv" \
  --llm_rule_path "$RESOURCES/rules/llm_audited_rules.csv" \
  --high_order_rule_path "$RESOURCES/rules/high_order_rules.csv" \
  --path_rule_path "$RESOURCES/rules/path_rules.csv" \
  --treatment_pair_rule_path "$RESOURCES/rules/treatment_pair_rules.csv" \
  --herb_pair_rule_path "$RESOURCES/rules/herb_pair_rules.csv" \
  --bert_model_name "${BERT_MODEL}" \
  --local_files_only \
  --epochs 60 \
  --batch_size 16 \
  --max_length 256 \
  --lr 2e-5 \
  --head_lr 1e-3 \
  --rule_lr 5e-4 \
  --fusion_lr 1e-3 \
  --weight_decay 0.01 \
  --warmup_ratio 0.1 \
  --dropout 0.1 \
  --rule_dropout 0.1 \
  --scheduled_sampling \
  --teacher_forcing_start 1.0 \
  --teacher_forcing_end 0.25 \
  --teacher_forcing_decay_epochs 30 \
  --labelwise_multilabel_gate \
  --herb_loss focal \
  --herb_focal_gamma 2.0 \
  --herb_focal_alpha 0.25 \
  --herb_soft_jaccard_weight 0.15 \
  --herb_bpr_weight 0.10 \
  --herb_bpr_hard_negatives 20 \
  --herb_bpr_random_negatives 10 \
  --herb_bpr_margin 0.2 \
  --herb_length_loss_weight 0.05 \
  --max_dynamic_herbs 40 \
  --multilabel_threshold 0.5 \
  --herb_top_k 13 \
  --early_stop_patience 12 \
  --min_delta 1e-4 \
  --gradient_accumulation_steps 1 \
  --use_amp \
  --pin_memory \
  --output_dir "${OUTPUT_DIR}" \
  2>&1 | tee "${OUTPUT_DIR}/train_console.log"

echo "Experiment saved to ${OUTPUT_DIR}"
