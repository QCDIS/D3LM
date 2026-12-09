#!/bin/bash
# All remaining experiments, in order, in one go. Run with NOTHING else on the GPU (inside tmux).
#   DRY=1 bash run_remaining.sh                         # print the commands only
#   bash run_remaining.sh 2>&1 | tee -a logs/run_remaining.log
#   QUANT=1 bash run_remaining.sh ...                   # also AWQ + serving (run_quant.sh, ~3-4 h, optional)
# Every step is skipped if its result exists, so the script can be restarted at any time.
#   1. climate 14-layer stage-1 model (only if its checkpoint is gone; its evaluation is kept)   ~1 h
#   2. low-rank seam adapters on the gradual model: climate + PubMedQA (run_lowrank.sh)          ~2 h + ~8 h
#   3. climate gradual 32 -> 14 -> 7 with forward KL + CE + hidden (missing climate row)          ~1.6 h
#   4. energy benchmark of the 14-layer Qwen architecture (code 14-layer row of the energy table) ~15 min
#   5. batch-1 benchmarks: latency, tokens/s, memory for every architecture (run_latency.sh)      ~1.5 h
#   6. optional (QUANT=1): AWQ teacher, batch-size sweep, vLLM serving (run_quant.sh)            ~3-4 h
#   7. all tables -> results/final_tables.txt
set -f
set -o pipefail
export PYTORCH_ALLOC_CONF=expandable_segments:True
mkdir -p logs results
run() { echo "+ $*"; [ -n "$DRY" ] || "$@"; }
step() { echo; echo "=================== $* ($(date '+%d %b %H:%M'))"; }
CCFG=configs/climate_llama_L7.yaml
P14C=runs/climate_llama31-8b-p14_ce_1500st/best

step "1. climate 14-layer stage-1 model"
if [ -d $P14C ]; then echo "exists: $P14C"; else
  run python train.py --config $CCFG --set run_name=climate_llama31-8b-p14_ce_1500st student.num_layers=14 \
      train.objective=sft train.optimizer=adamw_8bit train.max_steps=1500 train.gradient_checkpointing=true \
      train.batch_size=2 train.grad_accum=16 2>&1 | tee logs/train_climate_llama31-8b-p14_ce_1500st_rebuild.log
fi

step "2. low-rank: climate + PubMedQA"
if [ -n "$DRY" ]; then echo "+ bash run_lowrank.sh"; else bash run_lowrank.sh; fi

step "3. climate gradual + hidden"
n=climate_llama31-8b-p14-p7_kdhid_1500st
if [ -f eval/$n/climate/metrics.json ]; then echo "done: $n"
elif [ -d $P14C ] || [ -n "$DRY" ]; then
  S="student.num_layers=7 student.source=$P14C train.ce_weight=0.3 train.hidden_weight=1.0 train.max_steps=1500 train.gradient_checkpointing=true"
  run python train.py --config $CCFG --set run_name=$n $S train.batch_size=2 train.grad_accum=16 2>&1 | tee logs/train_$n.log \
    || run python train.py --config $CCFG --set run_name=$n $S train.batch_size=1 train.grad_accum=32 2>&1 | tee logs/train_${n}_retry.log
  { [ -d runs/$n/best ] || [ -n "$DRY" ]; } && run python evaluate.py --config $CCFG --name $n --model runs/$n/best \
      --reference climate_teacher 2>&1 | tee logs/eval_$n.log
  { [ -d runs/$n/best ] || [ -n "$DRY" ]; } && run python layer_activity.py --config $CCFG --model runs/$n/best
else echo "MISSING $P14C (step 1 failed?)"; fi
# the 14-layer climate model is no longer needed once both climate runs that start from it are evaluated
[ -z "$KEEP" ] && [ -f eval/$n/climate/metrics.json ] \
    && [ -f eval/climate_llama31-8b-p14-p7_lowrank_1500st/climate/metrics.json ] && run rm -rf $P14C

step "4. energy benchmark, 14-layer Qwen architecture"
if [ -f bench/code__p14.json ]; then echo "done: bench/code__p14.json"; else
  [ -d runs/bench_qwen25coder-7b-p14/best ] || run python train.py --config configs/code_qwen_L7.yaml \
      --set run_name=bench_qwen25coder-7b-p14 student.num_layers=14 train.objective=sft train.max_steps=1 train.lr=0 train.eval_every=1
  run python energy_benchmark.py --config configs/code_qwen_L7.yaml --name code__p14 \
      --model runs/bench_qwen25coder-7b-p14/best --batch-sizes 32 --n-prompts 64 2>&1 | tee logs/bench_code__p14.log
fi

step "5. batch-1 benchmarks (latency, tokens/s, memory)"
if [ -n "$DRY" ]; then echo "+ bash run_latency.sh"; else bash run_latency.sh; fi
[ -n "$DRY" ] || echo "batch-1 files: $(set +f; ls bench/*__bs1.json 2>/dev/null | wc -l) (expected: one per bench/<dataset>__<arch>.json)"

if [ -n "$QUANT" ]; then
  step "6. AWQ, batch-size sweep, vLLM serving"
  if [ -n "$DRY" ]; then echo "+ bash run_quant.sh"; else bash run_quant.sh; fi
fi

step "7. tables"
if [ -z "$DRY" ]; then
  { python print_results.py; python energy_table.py; python efficiency_table.py
    [ -n "$QUANT" ] && python serving_table.py; } 2>&1 | tee results/final_tables.txt
fi
grep -h -E "FAILED|MISSING" logs/run_remaining.log logs/run_lowrank.log 2>/dev/null | sort -u
echo "all done: tables in results/final_tables.txt"