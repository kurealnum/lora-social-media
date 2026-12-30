import csv, re, sys
SRC = sys.argv[1]
PATS = {
    "email": r"[\w.+-]+@[\w-]+\.[\w.-]+",
    "phone": r"(?:\+?\d[\d\s().-]{7,}\d)",
    "street_addr": r"\b\d{1,5}\s+(?:[A-Z][\w.]*\s){1,4}(?:St|Street|Ave|Avenue|Rd|Road|Blvd|Dr|Drive|Ln|Lane|Way|Ct|Court)\b",
    "api_key_like": r"\b(?:sk-|ghp_|xox[bpas]-|AKIA|AIza)[\w-]{8,}|\b[A-Za-z0-9_\-]{32,}\b",
    "password_word": r"(?i)\b(?:password|passwd|pwd|passcode|secret|token)\b\s*[:=is]*\s*\S+",
    "url": r"https?://\S+",
}
rows = list(csv.DictReader(open(SRC, encoding="utf-8", newline="")))
for r in rows:
    t = r["Post text"]
    for name, p in PATS.items():
        for m in re.finditer(p, t):
            print(f"{r['Post id']}\t{name}\t{m.group(0)!r}\t| {t[:90]!r}")
