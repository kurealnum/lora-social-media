"""Step 4: build chat-format train.jsonl / val.jsonl (90/10, seeded shuffle) and check them."""
import json
import random
import statistics
import sys
from pathlib import Path

from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_base import MODEL_ID

SEED = 1337
DATA = Path(sys.argv[1])  # output/data
posts = [json.loads(l) for l in (DATA / "clean_posts.jsonl").read_text(encoding="utf-8").splitlines()]
prompts = json.loads((DATA / "prompts.json").read_text(encoding="utf-8"))
missing = [p["id"] for p in posts if p["id"] not in prompts]
assert not missing, f"no prompt for {missing}"

examples = [
    {"id": p["id"], "messages": [
        {"role": "user", "content": prompts[p["id"]]},
        {"role": "assistant", "content": p["text"]},
    ]}
    for p in posts
]
rng = random.Random(SEED)
rng.shuffle(examples)
n_val = max(1, round(len(examples) * 0.10))
val, train = examples[:n_val], examples[n_val:]

# leakage check: no post id or post text in both splits
tr_ids = {e["id"] for e in train}; va_ids = {e["id"] for e in val}
tr_txt = {e["messages"][1]["content"] for e in train}; va_txt = {e["messages"][1]["content"] for e in val}
assert not (tr_ids & va_ids), "id overlap"
assert not (tr_txt & va_txt), "text overlap"

for name, rows in [("train", train), ("val", val)]:
    with (DATA / f"{name}.jsonl").open("w", encoding="utf-8") as f:
        for e in rows:
            f.write(json.dumps({"messages": e["messages"]}, ensure_ascii=False) + "\n")

# every line parses; roles right
for name in ["train", "val"]:
    for line in (DATA / f"{name}.jsonl").read_text(encoding="utf-8").splitlines():
        obj = json.loads(line)
        assert [m["role"] for m in obj["messages"]] == ["user", "assistant"]

tok = AutoTokenizer.from_pretrained(MODEL_ID)
def ntok(e):
    text = tok.apply_chat_template(e["messages"], tokenize=False, add_generation_prompt=False, enable_thinking=False)
    return len(tok(text).input_ids)
lens = [ntok(e) for e in train + val]
q = statistics.quantiles(lens, n=10)
summary = {
    "seed": SEED, "train": len(train), "val": len(val),
    "token_len_min": min(lens), "token_len_max": max(lens), "token_len_mean": round(statistics.mean(lens), 1),
    "token_len_p10_p50_p90": [int(q[0]), int(statistics.median(lens)), int(q[8])],
    "val_ids": sorted(va_ids),
}
(DATA / "split_summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
print(json.dumps(summary, indent=1))
