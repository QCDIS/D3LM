#!/bin/bash
# Low-rank seam adapters (rank 64) on the gradual model (32 -> 14 -> 7), climate and PubMedQA (code: run_code_full.sh).
# Starts from the existing 14-layer stage-1 models; 150 steps adapters only, then everything (forward KL + CE).
#   bash run_lowrank.sh 2>&1 | tee -a logs/run_lowrank.log        (after run_code_full.sh; GPU otherwise idle)
set -f
set -o pipefail          # without it, "python ... | tee" hides a failed training and the retry never runs
export PYTORCH_ALLOC_CONF=expandable_segments:True
mkdir -p logs
LR="student.num_layers=7 train.ce_weight=0.3 train.gradient_checkpointing=true train.stitch_rank=64 train.stitch_steps=150"
lowrank() {   # lowrank <config> <dataset> <reference> <stage-1 checkpoint> <run name> <steps>
  local cfg=$1 ds=$2 ref=$3 src=$4 n=$5 steps=$6
  [ -f eval/$n/$ds/metrics.json ] && { echo "skip $n"; return; }
  [ -d $src ] || { echo "MISSING $src: retrain stage 1 first"; return; }
  python train.py --config $cfg --set run_name=$n $LR student.source=$src train.max_steps=$steps \
      train.batch_size=2 train.grad_accum=16 2>&1 | tee logs/train_$n.log \
    || python train.py --config $cfg --set run_name=$n $LR student.source=$src train.max_steps=$steps \
      train.batch_size=1 train.grad_accum=32 2>&1 | tee logs/train_${n}_retry.log
  [ -d runs/$n/best ] && python evaluate.py --config $cfg --name $n --model runs/$n/best --reference $ref 2>&1 | tee logs/eval_$n.log
  return 0
}
lowrank configs/climate_llama_L7.yaml climate climate_teacher runs/climate_llama31-8b-p14_ce_1500st/best \
        climate_llama31-8b-p14-p7_lowrank_1500st 1500                                     # ~2 h
lowrank configs/pubmedqa_full_llama_L7_chat.yaml pubmedqa teacher_chat runs/pubmedqa-full_llama31-8b-p14_ce_6500st/best \
        pubmedqa-full_llama31-8b-p14-p7_lowrank_6500st 6500                               # ~8 h
echo "all done"