r"""Runs the single-call pipeline (English plus Tamil, Hindi, Telugu, Bengali) over eval/sentences_en.csv.

usage (project root):  .venv-nlp\Scripts\python scripts\run_pipeline_eval.py
About 3 minutes: it waits 4.2 s between calls to stay under the free tier's 15 requests a minute.
Checks: English against the reference (exact and chrF), words the model added, and that each translation is
written in its own script. It cannot check that a translation is CORRECT: that needs a native speaker.
"""
import csv
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import sacrebleu

from src.phase2.checks import bad_scripts, extra_words, normalize
from src.phase2.pipeline import run_phase2
from src.phase2.sentence import MODEL

SLEEP = 4.2
LANGS = ["ta", "hi", "te", "bn"]
with open(os.path.join(ROOT, "eval", "sentences_en.csv"), encoding="utf-8") as f:
    rows = list(csv.DictReader(f))

out, hyps, refs, lat = [], [], [], []
exact = flagged = errors = 0
script_fail = {k: 0 for k in LANGS}
for r in rows:
    words = r["words"].split("|")
    try:
        res = run_phase2(words)
    except Exception as e:
        errors += 1
        print(f"{r['id']:>2} ERROR {' | '.join(words)}: {e}")
        out.append({**r, "error": str(e)})
        time.sleep(SLEEP)
        continue
    en, tr = res.get("english", ""), res.get("translations", {})
    added, bad = extra_words(words, en), bad_scripts(tr)
    ok = normalize(en) == normalize(r["reference"])
    exact += ok
    flagged += bool(added)
    for k in bad:
        script_fail[k] += 1
    hyps.append(en)
    refs.append(r["reference"])
    ms = res.get("latency_ms")
    if ms:
        lat.append(ms)
    print(f"{r['id']:>2} {'OK ' if ok else '   '}{' | '.join(words):<34} -> {en}"
          + ("" if ok else f"   [reference: {r['reference']}]")
          + (f"   [ADDED: {' '.join(added)}]" if added else "") + (f"   [SCRIPT: {' '.join(bad)}]" if bad else ""))
    out.append({**r, "english": en, **{k: tr.get(k, "") for k in LANGS}, "exact": int(ok),
                "added": " ".join(added), "bad_scripts": " ".join(bad), "latency_ms": ms or "", "error": ""})
    time.sleep(SLEEP)

done = len(rows) - errors
print(f"\nmodel {MODEL}: {done}/{len(rows)} answered, {errors} errors")
if done:
    print(f"English exact match {exact}/{done} | chrF {sacrebleu.corpus_chrf(hyps, [refs]).score:.1f} | sentences with added words {flagged}/{done}")
    print("translations failing the script check: " + ", ".join(f"{k} {n}" for k, n in script_fail.items()))
if lat:
    lat.sort()
    print(f"latency per call: median {lat[len(lat) // 2]:.0f} ms | p95 {lat[min(len(lat) - 1, int(len(lat) * 0.95))]:.0f} ms | max {lat[-1]:.0f} ms")
os.makedirs(os.path.join(ROOT, "outputs"), exist_ok=True)
path = os.path.join(ROOT, "outputs", f"pipeline_eval_{MODEL}.csv")
fields = ["id", "words", "reference", "pattern", "english"] + LANGS + ["exact", "added", "bad_scripts", "latency_ms", "error"]
with open(path, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=fields, restval="", extrasaction="ignore")
    w.writeheader()
    w.writerows(out)
print("saved", path)