import argparse, json, random, time, os
import pynvml
from vllm import LLM, SamplingParams

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--quant", default="none", help="none | fp8 | awq_marlin")
p.add_argument("--prompts", required=True, help="jsonl file")
p.add_argument("--field", default="prompt")
p.add_argument("--n", type=int, default=20)
p.add_argument("--out_tokens", type=int, default=128)
p.add_argument("--repeats", type=int, default=3)
p.add_argument("--seed", type=int, default=0)
p.add_argument("--tag", required=True)
a = p.parse_args()

rows = [json.loads(l) for l in open(a.prompts)]
random.seed(a.seed)
prompts = [r[a.field] for r in random.sample(rows, a.n)]

llm = LLM(model=a.model, dtype="bfloat16",
          quantization=None if a.quant == "none" else a.quant,
          gpu_memory_utilization=0.85, max_model_len=4096, seed=a.seed)
sp = SamplingParams(temperature=0.0, max_tokens=a.out_tokens, ignore_eos=True)
tok = llm.get_tokenizer()
prompts = [tok.apply_chat_template([{"role": "user", "content": x}], tokenize=False, add_generation_prompt=True) for x in prompts]

pynvml.nvmlInit()
h = pynvml.nvmlDeviceGetHandleByIndex(int(os.environ.get("CUDA_VISIBLE_DEVICES", "0").split(",")[0]))
e0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(h); time.sleep(5)
idle_w = (pynvml.nvmlDeviceGetTotalEnergyConsumption(h) - e0) / 1000 / 5
llm.generate(prompts[:4], sp)

res = []
for r in range(a.repeats):
    e0, t0 = pynvml.nvmlDeviceGetTotalEnergyConsumption(h), time.time()
    out = llm.generate(prompts, sp)
    e1, t1 = pynvml.nvmlDeviceGetTotalEnergyConsumption(h), time.time()
    toks = sum(len(o.outputs[0].token_ids) for o in out)
    res.append(dict(J_per_query=(e1 - e0) / 1000 / a.n, s=t1 - t0, tok_s=toks / (t1 - t0)))

mean = {k: sum(x[k] for x in res) / len(res) for k in res[0]}
rec = dict(tag=a.tag, model=a.model, quant=a.quant, n=a.n, out_tokens=a.out_tokens,
           idle_w=round(idle_w, 1), **{k: round(v, 2) for k, v in mean.items()}, runs=res)
print(json.dumps(rec))
with open("energy_vllm.jsonl", "a") as f:
    f.write(json.dumps(rec) + "\n")
