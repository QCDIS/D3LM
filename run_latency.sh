#!/bin/bash
# Batch-1 measurements (latency, tokens/s per request, memory footprint, energy) for every architecture that
# run_energy.sh benchmarked at batch 32. Reads model and precision from bench/<dataset>__<arch>.json and writes
# bench/<dataset>__<arch>__bs1.json. Run with NOTHING else on the GPU. About 2-3 min per file, ~1.5 h in total.
#   DRY=1 bash run_latency.sh
#   bash run_latency.sh 2>&1 | tee -a logs/run_latency.log
#   python efficiency_table.py
# no "set -f" here: the loop below needs the bench/*.json file pattern
mkdir -p logs
declare -A CFG=([pubmedqa]=configs/pubmedqa_full_llama_L7_chat.yaml [climate]=configs/climate_llama_L7.yaml
                [code]=configs/code_qwen_L7.yaml)
for f in bench/*__*.json; do
  case $f in *__bs1.json|*__bs_*|*__vllm_*) continue ;; esac
  name=$(basename $f .json); ds=${name%%__*}; out=bench/${name}__bs1.json
  [ -n "${CFG[$ds]}" ] && [ ! -f $out ] || continue
  read model precision < <(python -c "import json; b = json.load(open('$f')); print(b['model'], b['precision'])")
  echo "+ $name ($model, $precision)"
  [ -n "$DRY" ] || python energy_benchmark.py --config ${CFG[$ds]} --name ${name}__bs1 --model $model \
      --precision $precision --batch-sizes 1 --n-prompts 16 2>&1 | tee logs/bench_${name}__bs1.log
done
echo "all done"