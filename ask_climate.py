"""Ask the pruned 7-layer climate student questions in the terminal (optionally next to the teacher).

    python ask_climate.py                                   # best pruned student
    python ask_climate.py --model runs/<run>/best           # another checkpoint
    python ask_climate.py --compare                         # also show the teacher's answer
    python ask_climate.py --questions                       # run the built-in test questions
Type a question and press Enter; empty line or Ctrl-D to quit.
"""
import argparse
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

STUDENT = "runs/climate_llama31-8b-p14-p7_kdhid_1500st/best"
TEACHER = "meta-llama/Llama-3.1-8B-Instruct"
# the exact prompt format the climate students were trained on (no chat template)
PROMPT = "Answer the question clearly and accurately in at most 200 words.\n\nQuestion: {q}\nAnswer:"
QUESTIONS = [
    "Could painting every roof in a large city white offset the warming caused by a new coal power plant?",
    "If whale populations recovered to pre-whaling numbers, how much would the ocean's carbon uptake change?",
    "Would planting a forest across the Sahara help or harm the global climate?",
    "How would replacing all short-haul flights with electric aircraft change the climate effect of contrails?",
    "Does the heat released by large data centres measurably warm nearby rivers and lakes?",
    "If permafrost methane emissions doubled, how much sooner would we exceed 1.5 degrees of warming?",
    "Is it better for the climate to keep driving an old petrol car or to buy a new electric one today?",
]


def load(path):
    tok = AutoTokenizer.from_pretrained(path)
    model = AutoModelForCausalLM.from_pretrained(path, torch_dtype=torch.bfloat16).to("cuda").eval()
    return tok, model


@torch.no_grad()
def answer(tok, model, question, chat=False, max_new_tokens=384):
    text = PROMPT.format(q=question)
    if chat:   # the teacher was evaluated with its chat template
        text = tok.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)
    ids = tok(text, return_tensors="pt", add_special_tokens=not chat).to("cuda")
    t0 = time.perf_counter()
    out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False,
                         pad_token_id=tok.pad_token_id or tok.eos_token_id)
    new = out[0, ids["input_ids"].shape[1]:]
    secs = time.perf_counter() - t0
    return tok.decode(new, skip_special_tokens=True).strip(), len(new), secs


def show(name, result):
    text, n, secs = result
    print(f"\n--- {name}  ({n} tokens, {secs:.1f} s, {n / secs:.0f} tok/s)\n{text}")


ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--model", default=STUDENT)
ap.add_argument("--compare", action="store_true", help="also load the 8B teacher and show its answer")
ap.add_argument("--questions", action="store_true", help="ask the built-in questions instead of typing")
args = ap.parse_args()

student = load(args.model)
teacher = load(TEACHER) if args.compare else None
print(f"student: {args.model}" + (f"\nteacher: {TEACHER}" if teacher else ""))

def ask(q):
    print(f"\n=== {q}")
    show("pruned student (7 layers)", answer(*student, q))
    if teacher:
        show("teacher (32 layers)", answer(*teacher, q, chat=True))

if args.questions:
    for q in QUESTIONS:
        ask(q)
else:
    while True:
        try:
            q = input("\nQuestion> ").strip()
        except EOFError:
            break
        if not q:
            break
        ask(q)