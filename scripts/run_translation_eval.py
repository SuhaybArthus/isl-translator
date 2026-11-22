r"""Evaluates multilingual translation (Tamil, Hindi, Telugu, Bengali) on eval/translations.csv.

usage (project root):  .venv-nlp\Scripts\python scripts\run_translation_eval.py
"""
import csv
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import sacrebleu

from src.phase2.translate import LANGUAGES, MODEL, translate_all

rows = list(csv.DictReader(open(os.path.join(ROOT, "eval", "translations.csv"), encoding="utf-8")))
hyps = {code: [] for code in LANGUAGES}
refs = {code: [] for code in LANGUAGES}
out_rows = []
latencies = []

for r in rows:
    t0 = time.perf_counter()
    preds = translate_all(r["english"])
    dt_ms = (time.perf_counter() - t0) * 1000
    latencies.append(dt_ms)

    row_out = {"id": r["id"], "english": r["english"], "latency_ms": round(dt_ms, 1)}
    print(f"{r['id']:>2} ({dt_ms:>5.0f} ms) {r['english']}")
    for code, name in LANGUAGES.items():
        hyps[code].append(preds[code])
        refs[code].append(r[code])
        row_out[f"pred_{code}"] = preds[code]
        row_out[f"ref_{code}"] = r[code]
        print(f"    {name:<7}: {preds[code]}")
    out_rows.append(row_out)
    time.sleep(4.2)  # stay safely under 15 RPM free-tier limit

print(f"\n=== Model: {MODEL} | Median latency: {sorted(latencies)[len(latencies)//2]:.0f} ms ===")
for code, name in LANGUAGES.items():
    chrf = sacrebleu.corpus_chrf(hyps[code], [refs[code]]).score
    bleu = sacrebleu.corpus_bleu(hyps[code], [refs[code]]).score
    print(f"  {name:<7} ({code}): chrF = {chrf:5.1f} | BLEU = {bleu:5.1f}")

os.makedirs(os.path.join(ROOT, "outputs"), exist_ok=True)
out_path = os.path.join(ROOT, "outputs", f"translation_eval_{MODEL}.csv")
with open(out_path, "w", newline="", encoding="utf-8-sig") as f:
    w = csv.DictWriter(f, fieldnames=list(out_rows[0]))
    w.writeheader()
    w.writerows(out_rows)
print("saved", out_path)