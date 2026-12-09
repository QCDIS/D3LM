#!/bin/bash
# Code domain on the FULL Self-OSS-Instruct set (configs/code_full_qwen_L7.yaml): teacher answers, then every
# trained row of the code table, evaluation and layer picture. Run names: code-full_<model>_<method>_1500st.
#   DRY=1 bash run_code_full.sh                       # print the commands only
#   bash run_code_full.sh 2>&1 | tee -a logs/run_code_full.log
# Untrained rows (teacher, INT8, NF4, zero-shot) are not re-run: the test set is the same.
# Finished steps are skipped; a failed training is retried once with batch 1 x 32. Checkpoints are deleted after
# evaluation and picture (KEEP=1 keeps them), except the 14-layer stage-1 model that the gradual runs start from.
# Run with NOTHING else on the GPU. About 22-24 h in total.
set -f
set -o pipefail
export PYTORCH_ALLOC_CONF=expandable_segments:True
mkdir -p logs
run() { echo "+ $*"; [ -n "$DRY" ] || "$@"; }
CFG=configs/code_full_qwen_L7.yaml
COMMON="train.max_steps=1500 train.ce_weight=0.3 train.gradient_checkpointing=true"
P7="student.init=teacher_layers student.num_layers=7"
SMALL="student.init=pretrained student.freeze=[] train.lr=2e-5"
P14=runs/code-full_qwen25coder-7b-p14_ce_1500st/best

te() {   # te <run> <extra --set args...>: train, evaluate, picture
  local n=$1; shift
  local m=eval/$n/code/metrics.json
  if [ ! -f runs/$n/summary.json ] && [ ! -f $m ]; then
    run python train.py --config $CFG --set run_name=$n $COMMON "$@" train.batch_size=2 train.grad_accum=16 \
        2>&1 | tee logs/train_$n.log \
      || run python train.py --config $CFG --set run_name=$n $COMMON "$@" train.batch_size=1 train.grad_accum=32 \
           2>&1 | tee logs/train_${n}_retry.log \
      || { echo "FAILED $n"; return 0; }
  fi
  if [ -d runs/$n/best ] || [ -n "$DRY" ]; then
    [ -f $m ] || run python evaluate.py --config $CFG --name $n --model runs/$n/best --reference code_teacher \
        --metrics chrf 2>&1 | tee logs/eval_$n.log
    [ -f results/layer_activity/code__$n.png ] || run python layer_activity.py --config $CFG --model runs/$n/best
    [ -z "$KEEP" ] && [ "runs/$n/best" != "$P14" ] && [ -f $m ] && run rm -rf runs/$n/best
  fi
  return 0
}

# 1. splits (same test and validation, all remaining instructions as train) + teacher answers (vLLM, ~1-2 h)
[ -f data/teacher_full/qwen25-coder-7b-it-chat/code_train.jsonl ] || run python prepare_data.py --config $CFG --vllm

# 2. depth pruning of Qwen2.5-Coder-7B to 7 layers
te code-full_qwen25coder-7b-p7_sft_1500st     $P7 train.objective=sft
te code-full_qwen25coder-7b-p7_sftgold_1500st $P7 train.objective=sft train.targets=gold
te code-full_qwen25coder-7b-p7_kd_1500st      $P7
te code-full_qwen25coder-7b-p7_kdhid_1500st   $P7 train.hidden_weight=1.0
# gradual 28 -> 14 -> 7
te code-full_qwen25coder-7b-p14_ce_1500st     student.init=teacher_layers student.num_layers=14 train.objective=sft
if [ -d $P14 ] || [ -n "$DRY" ]; then
  te code-full_qwen25coder-7b-p14-p7_kd_1500st    $P7 student.source=$P14
  te code-full_qwen25coder-7b-p14-p7_kdhid_1500st $P7 student.source=$P14 train.hidden_weight=1.0
  # low-rank seam adapters (rank 64) on the gradual model: 150 steps adapters only, then everything
  te code-full_qwen25coder-7b-p14-p7_lowrank_1500st $P7 student.source=$P14 train.stitch_rank=64 train.stitch_steps=150
  [ -z "$KEEP" ] && [ -f eval/code-full_qwen25coder-7b-p14-p7_kdhid_1500st/code/metrics.json ] \
      && [ -f eval/code-full_qwen25coder-7b-p14-p7_lowrank_1500st/code/metrics.json ] && run rm -rf $P14
fi

# 3. distillation into Qwen2.5-Coder-1.5B (same tokenizer)
te code-full_qwen25coder-1.5b_kd_1500st      $SMALL student.pretrained=Qwen/Qwen2.5-Coder-1.5B-Instruct train.optimizer=adamw_8bit
te code-full_qwen25coder-1.5b_sftgold_1500st $SMALL student.pretrained=Qwen/Qwen2.5-Coder-1.5B-Instruct train.optimizer=adamw_8bit \
                                             train.objective=sft train.targets=gold

# 4. other small models: KD + CE where the tokenizer matches (Qwen2.5-1.5B), CE otherwise
te code-full_qwen25-1.5b_kd_1500st   $SMALL student.pretrained=Qwen/Qwen2.5-1.5B-Instruct train.optimizer=adamw_8bit
te code-full_smollm2-1.7b_sft_1500st $SMALL student.pretrained=HuggingFaceTB/SmolLM2-1.7B-Instruct train.objective=sft train.optimizer=adamw
te code-full_gemma3-1b_sft_1500st    $SMALL student.pretrained=google/gemma-3-1b-it train.objective=sft train.optimizer=adamw

grep -h FAILED logs/run_code_full.log 2>/dev/null | sort -u
echo "all done"