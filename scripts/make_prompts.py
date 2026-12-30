"""Step 4 helper: write one short topic sentence per post with the local base model.

Reads output/data/clean_posts.jsonl, writes output/data/prompts.json {post_id: prompt}.
The post text itself is never sent anywhere except the local model.
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from load_base import load

DATA = Path(sys.argv[1])
OUT = Path(sys.argv[2])

model, tok = load()
model.eval()

posts = [json.loads(l) for l in DATA.read_text(encoding="utf-8").splitlines()]
tok.padding_side = "left"
prompts = {}
for p in posts:
    msgs = [{
        "role": "user",
        "content": "Here is a social media post:\n\n" + p["text"] +
                   "\n\nWrite one short sentence (under 20 words) describing what this post is about. "
                   "Output only that sentence, no quotes.",
    }]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    inputs = tok(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=60, do_sample=False)
    desc = tok.decode(out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip().strip('"')
    prompts[p["id"]] = desc.split("\n")[0].strip()
    print(p["id"], "->", prompts[p["id"]], flush=True)

OUT.write_text(json.dumps(prompts, ensure_ascii=False, indent=1), encoding="utf-8")
print("prompts written:", len(prompts))
