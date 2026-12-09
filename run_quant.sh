#!/bin/bash
# Quantization experiments that bitsandbytes alone cannot answer. Run with NOTHING else on the GPU.
#   DRY=1 bash run_quant.sh                       # print the commands only
#   bash run_quant.sh 2>&1 | tee -a logs/run_quant.log
#   python print_results.py && python energy_table.py && python serving_table.py
#
# A. AWQ-INT4 teacher (pre-quantized checkpoints): quality on all 3 datasets + energy per query (HF, batch 32),
#    so quantization is not judged by bitsandbytes alone. Needs: pip install autoawq (transformers loads AWQ with it).
# B. Batch size 1 / 8 / 32 for the BF16, INT8, NF4 and AWQ teacher (PubMedQA): at small batches decoding is
#    memory-bound, where 4-bit weights can pay off.
# C. Serving under load with vLLM (PubMedQA): TTFT, TPOT, throughput, max rate under the SLO, J/request for the
#    BF16 and AWQ teacher, the 7-layer pruned model and Llama-3.2-1B. Needs: vllm installed.
# Finished files are skipped. About 3-4 h in total.
set -f
mkdir -p logs bench
run() { echo "+ $*"; [ -n "$DRY" ] || "$@"; }
LLAMA=meta-llama/Llama-3.1-8B-Instruct
LLAMA_AWQ=hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4
QWEN_AWQ=Qwen/Qwen2.5-Coder-7B-Instruct-AWQ
B="--batch-sizes 32 --n-prompts 64"

# A. AWQ teacher: quality, then energy per query (same settings as run_energy.sh)
for spec in "configs/pubmedqa_full_llama_L7_chat.yaml pubmedqa teacher_chat llama31-8b $LLAMA_AWQ" \
            "configs/climate_llama_L7.yaml climate climate_teacher llama31-8b $LLAMA_AWQ" \
            "configs/code_qwen_L7.yaml code code_teacher qwen25coder-7b $QWEN_AWQ"; do
  set -- $spec; cfg=$1; ds=$2; ref=$3; t=$4; m=$5
  metrics=""; [ $ds = code ] && metrics="--metrics chrf"
  [ -f eval/${ds}_${t}_awq/$ds/metrics.json ] || run python evaluate.py --config $cfg --name ${ds}_${t}_awq --model $m \
      --precision awq --chat-template --reference $ref $metrics 2>&1 | tee logs/eval_${ds}_${t}_awq.log
  [ -f bench/${ds}__teacher_awq.json ] || run python energy_benchmark.py --config $cfg --name ${ds}__teacher_awq \
      --model $m --precision awq $B 2>&1 | tee logs/bench_${ds}__teacher_awq.log
done

# B. batch-size sweep, PubMedQA teacher
cfg=configs/pubmedqa_full_llama_L7_chat.yaml
for p in bf16 int8 nf4 awq; do
  m=$LLAMA; [ $p = awq ] && m=$LLAMA_AWQ
  [ -f bench/pubmedqa__bs_teacher_$p.json ] || run python energy_benchmark.py --config $cfg --name pubmedqa__bs_teacher_$p \
      --model $m --precision $p --batch-sizes 1 8 32 --n-prompts 64 2>&1 | tee logs/bench_pubmedqa__bs_teacher_$p.log
done

# C. serving under load (vLLM), PubMedQA
V="--vllm --rates 2 8 32 --n-requests 300"
[ -f bench/pubmedqa__vllm_teacher.json ]     || run python energy_benchmark.py --config $cfg --name pubmedqa__vllm_teacher --model $LLAMA $V
[ -f bench/pubmedqa__vllm_teacher_awq.json ] || run python energy_benchmark.py --config $cfg --name pubmedqa__vllm_teacher_awq --model $LLAMA_AWQ $V --quantization awq
[ -f bench/pubmedqa__vllm_p7.json ]          || run python energy_benchmark.py --config $cfg --name pubmedqa__vllm_p7 --model runs/bench_llama31-8b-p7/best $V
[ -f bench/pubmedqa__vllm_llama32-1b.json ]  || run python energy_benchmark.py --config $cfg --name pubmedqa__vllm_llama32-1b --model meta-llama/Llama-3.2-1B-Instruct $V
echo "all done"