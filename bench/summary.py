"""Summarize saved CSV results. Group comparisons by actual output length."""
import csv
from pathlib import Path
from statistics import mean
import sys

paths = [Path(f) for f in sys.argv[1:]] or [Path(__file__).with_name("results.csv")]
rows = []
for path in paths:
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows.extend(csv.DictReader(f))
for n, key in sorted({(int(r["predicted_n"]), r["input"]) for r in rows}, reverse=True):
    group = [r for r in rows if r["input"] == key and int(r["predicted_n"]) == n]
    assert len({r["input_sha"] for r in group}) == 1
    assert all(int(r["cache_n"]) == 0 and int(r["prompt_n"]) == 31744 for r in group)
    tg = {}
    for mode in ["fixed", "adaptive"]:
        sample = [r for r in group if r["mode"] == mode]
        if not sample:
            continue
        pp = mean(float(r["pp"]) for r in sample)
        tg[mode] = mean(float(r["tg"]) for r in sample)
        accepted = sum(int(r["draft_accepted"]) for r in sample)
        drafted = sum(int(r["draft_n"]) for r in sample)
        print(f"{n} {key:5} {mode:8} n={len(sample)} PP {pp:.2f} TG {tg[mode]:.2f} accepted {accepted}/{drafted}")
    if len(tg) == 2:
        print(f'  TG change {100*(tg["adaptive"]/tg["fixed"]-1):+.2f}%')
    if n == 192:
        print("  matching output hashes", len({r["output_sha"] for r in group}) == 1)
