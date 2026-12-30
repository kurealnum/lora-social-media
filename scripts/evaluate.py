"""Step 7: side-by-side base vs base+adapter on held-out val prompts.

Usage: python scripts/evaluate.py output/data output
Writes output/eval.md (table, no quality score) and output/logs/eval_raw.json.
Sampling: temperature 0.8, top_p 0.9, fixed seed, same seed for both models.
"""
import difflib
import json
import sys
from pathlib import Path

import torch
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_base import load

DATA = Path(sys.argv[1])
OUT = Path(sys.argv[2])
SEED = 1337
ADAPTER = OUT / "adapter"
MAX_NEW = 160

val = [json.loads(l) for l in (DATA / "val.jsonl").read_text(encoding="utf-8").splitlines()]
train_posts = [json.loads(l)["messages"][1]["content"] for l in (DATA / "train.jsonl").read_text(encoding="utf-8").splitlines()]

model, tok = load()
# PeftModel.from_pretrained fails on this quantized/offloaded model (meta tensors), so build the
# same LoRA config and load the saved adapter weights by hand. The base model is run with
# disable_adapter(), so both outputs come from one set of base weights.
model = get_peft_model(model, LoraConfig(**json.loads((ADAPTER / "adapter_config.json").read_text())))
sd = load_file(str(ADAPTER / "adapter_model.safetensors"))
# saved keys lack the adapter name ("...lora_A.weight"); the live model uses "...lora_A.default.weight"
sd = {k.replace(".lora_A.weight", ".lora_A.default.weight").replace(".lora_B.weight", ".lora_B.default.weight"): v
      for k, v in sd.items()}
res = model.load_state_dict(sd, strict=False)
assert not res.unexpected_keys, res.unexpected_keys
model.eval()


def generate(m, user_prompt: str) -> str:
    text = tok.apply_chat_template([{"role": "user", "content": user_prompt}], tokenize=False,
                                   add_generation_prompt=True, enable_thinking=False)
    ids = tok(text, return_tensors="pt", add_special_tokens=False).input_ids.to("cuda:0")
    torch.manual_seed(SEED)
    with torch.no_grad():
        out = m.generate(ids, max_new_tokens=MAX_NEW, do_sample=True, temperature=0.8, top_p=0.9,
                         pad_token_id=tok.pad_token_id or tok.eos_token_id)
    return tok.decode(out[0][ids.shape[1]:], skip_special_tokens=True).strip()


def max_overlap(reply: str):
    best, best_post = 0.0, ""
    for p in train_posts:
        r = difflib.SequenceMatcher(None, reply, p, autojunk=False).ratio()
        if r > best:
            best, best_post = r, p
    return best, best_post


rows = []
for e in val:
    user = e["messages"][0]["content"]
    with model.disable_adapter():
        base = generate(model, user)
    rows.append({"prompt": user, "reference": e["messages"][1]["content"], "base": base,
                 "adapter": generate(model, user)})
    print("done", len(rows), flush=True)

for r in rows:
    r["overlap_base"], _ = max_overlap(r["base"])
    r["overlap_adapter"], r["overlap_adapter_post"] = max_overlap(r["adapter"])

(OUT / "logs").mkdir(parents=True, exist_ok=True)
(OUT / "logs" / "eval_raw.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")


def cell(s: str) -> str:
    return s.replace("|", "\\|").replace("\n", " ⏎ ")


lines = [
    "# Side-by-side: base vs base + adapter",
    "",
    f"Sampling: temperature 0.8, top_p 0.9, seed {SEED}, max_new_tokens {MAX_NEW}. "
    f"Prompts: {len(rows)} held-out val prompts (val.jsonl). Outputs are not scored here.",
    "",
    "Memorization check: flagged if a reply is more than 80% similar (character SequenceMatcher ratio) "
    "to any training post. Ratio shown per reply.",
    "",
    "| # | Prompt (topic) | Reference (real post) | Base | Base + adapter | Overlap base | Overlap adapter | Flag |",
    "|---|---|---|---|---|---|---|---|",
]
flags = []
for i, r in enumerate(rows, 1):
    flag = []
    if r["overlap_base"] > 0.8:
        flag.append("base>80%")
    if r["overlap_adapter"] > 0.8:
        flag.append("adapter>80%")
    if flag:
        flags.append((i, flag))
    lines.append(f"| {i} | {cell(r['prompt'])} | {cell(r['reference'])} | {cell(r['base'])} | "
                 f"{cell(r['adapter'])} | {r['overlap_base']:.2f} | {r['overlap_adapter']:.2f} | {', '.join(flag)} |")
lines += ["", "## Memorization flags", ""]
lines += [f"- row {i}: {', '.join(f)}" for i, f in flags] or ["- none"]
(OUT / "eval.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("wrote", OUT / "eval.md", "flags:", flags)
