"""Steps 2-4: parse the X analytics export, clean, dedupe, and write train/val JSONL.

Prompt generation (step 4) is done separately by scripts/make_prompts.py, which
writes output/data/prompts.json. This script writes clean_posts.jsonl and the
filter report; split_data.py then builds train/val files from those.
"""
import csv
import json
import re
import sys
from difflib import SequenceMatcher
from pathlib import Path

SRC = Path(sys.argv[1])
OUT = Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)

URL_RE = re.compile(
    r"https?://\S+"
    r"|(?:www\.)?[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.(?:com|io|ai|dev|org|net|co|app|me|xyz|so)(?:/\S*)?",
    re.IGNORECASE,
)
MENTION_RE = re.compile(r"@\w+(?:['’]s)?")
DUP_THRESHOLD = 0.9

report = []  # (stage, count)


def norm(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", t.lower())).strip()


with SRC.open(encoding="utf-8", newline="") as f:
    rows = list(csv.DictReader(f))
report.append(("Raw X posts in export", len(rows)))

# Filter 1: retweets (none expected in this export, checked anyway)
posts = [r for r in rows if not r["Post text"].startswith("RT @")]
report.append(("After dropping retweets (RT @)", len(posts)))

# Filter 2: replies to other people (leading @mention)
dropped_replies = [r["Post id"] for r in posts if r["Post text"].lstrip().startswith("@")]
posts = [r for r in posts if not r["Post text"].lstrip().startswith("@")]
report.append((f"After dropping replies (leading @), removed {len(dropped_replies)}", len(posts)))

# Step 3 cleaning: strip URLs and @mentions (text otherwise untouched)
cleaned = []
urls_removed = mentions_removed = 0
for r in posts:
    t = r["Post text"]
    urls_removed += len(URL_RE.findall(t))
    mentions_removed += len(MENTION_RE.findall(t))
    t = URL_RE.sub("", t)
    t = MENTION_RE.sub("", t)
    t = re.sub(r"[ \t]{2,}", " ", t)
    t = re.sub(r" +([,.!?;:])", r"\1", t)  # tidy space left before punctuation
    t = t.strip()
    cleaned.append({"id": r["Post id"], "date": r["Date"], "text": t, "orig": r["Post text"]})
report.append((f"URLs removed: {urls_removed}, @mentions removed: {mentions_removed} (text otherwise unchanged)", len(cleaned)))

# Filter 4: empty or link/mention-only (nothing but punctuation left after cleaning)
before = len(cleaned)
kept, dropped_thin = [], []
for c in cleaned:
    if not re.search(r"\w", c["text"]):
        dropped_thin.append(c)
    else:
        kept.append(c)
cleaned = kept
report.append((f"After dropping empty/link-only (no word characters after cleaning), removed {before - len(cleaned)}", len(cleaned)))

# Filter 5: exact and near-duplicate (normalized similarity > 0.9); keep first occurrence
deduped, dropped_dups = [], []
seen_norm = []
for c in cleaned:
    n = norm(c["text"])
    dup_of = None
    for prev_id, prev_n in seen_norm:
        if n == prev_n or SequenceMatcher(None, n, prev_n).ratio() > DUP_THRESHOLD:
            dup_of = prev_id
            break
    if dup_of is None:
        deduped.append(c)
        seen_norm.append((c["id"], n))
    else:
        dropped_dups.append((c["id"], dup_of))
report.append((f"After dedupe (similarity > {DUP_THRESHOLD}), removed {len(dropped_dups)}", len(deduped)))

with (OUT / "clean_posts.jsonl").open("w", encoding="utf-8") as f:
    for c in deduped:
        f.write(json.dumps(c, ensure_ascii=False) + "\n")

lines = ["# Filter report", "", "| Stage | Count |", "|---|---|"]
lines += [f"| {s} | {n} |" for s, n in report]
lines += ["", "## Dropped as replies", *[f"- {i}" for i in dropped_replies]]
lines += ["", "## Dropped as empty/link-only", *[f"- {c['id']}: {c['orig']!r}" for c in dropped_thin]]
lines += ["", "## Dropped as duplicates (dropped id -> kept id)", *[f"- {a} -> {b}" for a, b in dropped_dups]]
(OUT / "filter_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

for s, n in report:
    print(f"{n:>5}  {s}")
print("clean posts written:", len(deduped))
