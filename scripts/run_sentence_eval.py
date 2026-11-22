r"""Runs the sentence builder on eval/sentences_en.csv and reports what it did.

usage (project root):  .venv-nlp\Scripts\python scripts\run_sentence_eval.py
Needs GEMINI_API_KEY in .env. Exact match is strict (it misses valid variants such as "I'm"), so read the
list as well as the numbers. 'added' lists words that are not signed words or small function words.
"""
import csv
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import sacrebleu

from src.phase2.checks import extra_words, normalize
from src.phase2.sentence import MODEL, build_sentence

rows = list(csv.DictReader(open(os.path.join(ROOT, "eval", "sentences_en.csv"), encoding="utf-8")))
meta_path = os.path.join(ROOT, "models", "final_v1.meta.json")
labels_path = os.path.join(ROOT, "configs", "labels.json")
if os.path.exists(meta_path):
    known = set(json.load(open(meta_path, encoding="utf-8")).get("labels", []))
elif os.path.exists(labels_path):
    known = set(json.load(open(labels_path, encoding="utf-8")))
else:
    known = set()

hyps, refs, out_rows, exact, flagged = [], [], [], 0, 0
for r in rows:
    words = r["words"].split("|")
    unknown = [w for w in words if known and w not in known]
    if unknown:
        print(f"WARNING row {r['id']}: not a model label: {unknown}")
    hyp = build_sentence(words)
    added = extra_words(words, hyp)
    ok = normalize(hyp) == normalize(r["reference"])
    exact += ok
    flagged += bool(added)
    hyps.append(hyp); refs.append(r["reference"])
    out_rows.append({**r, "output": hyp, "exact": int(ok), "added": " ".join(added)})
    print(f"{r['id']:>2} {'OK ' if ok else '   '}{' | '.join(words):<34} -> {hyp}"
          + (f"   [reference: {r['reference']}]" if not ok else "") + (f"   [ADDED: {' '.join(added)}]" if added else ""))
    time.sleep(4.2)                                   # stay under 15 RPM free-tier limit

chrf = sacrebleu.corpus_chrf(hyps, [refs]).score
print(f"\nmodel {MODEL}: exact match {exact}/{len(rows)} | chrF {chrf:.1f} | sentences with added words {flagged}/{len(rows)}")
os.makedirs(os.path.join(ROOT, "outputs"), exist_ok=True)
path = os.path.join(ROOT, "outputs", f"sentence_eval_{MODEL}.csv")
with open(path, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
    w.writeheader(); w.writerows(out_rows)
print("saved", path)