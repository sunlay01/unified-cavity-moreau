"""Check archived pairings without importing training code or accessing a GPU."""
import csv
from collections import Counter
from pathlib import Path
from statistics import mean, median

root = Path(__file__).resolve().parent / "results"


def rows(name):
    with (root / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


strict = rows("strict_cells.csv")
wga = rows("strict_wga.csv")
assert len(strict) == 6 and len(wga) == 3124
assert all(r["passed"] == "True" for r in strict)
assert Counter(r["cell"] for r in wga) == {r["cell"]: int(r["wga_total"]) for r in strict}
assert all(float(r["first"]) == float(r["second"]) for r in wga)
print("Strict repeat", len(strict), len(wga))

pairs = rows("q_source_pairs.csv")
cells = {r["cell"] for r in pairs}
heads = {"sf_final", "sf_best", "soup_final", "soup_best"}
assert len(cells) == 16 and len(pairs) == 64
assert {(r["cell"], r["head"]) for r in pairs} == {(c, h) for c in cells for h in heads}
for r in pairs:
    assert round(float(r["held"]) - float(r["train"]), 2) == float(r["delta_pp"])
for head in sorted(heads):
    subset = [r for r in pairs if r["head"] == head]
    for tag in ("", "18", "50", "cm"):
        ds = [float(r["delta_pp"]) for r in subset if r["cell"].startswith(tag)]
        print(head, tag or "all", mean(ds), median(ds),
              sum(d > 0 for d in ds), ds.count(0), sum(d < 0 for d in ds))
    print(Counter(r["original"] for r in subset))

loo = rows("single_cavity_pairs.csv")
ids = {r["id"] for r in loo}
assert len(ids) == 24 and len(loo) == 240
assert {(r["id"], int(r["step"])) for r in loo} == {
    (i, step) for i in ids for step in range(120, 1201, 120)
}
final = [r for r in loo if r["step"] == "1200"]
for key in ("raw", "estimate"):
    print(key, mean(abs(float(r[key]) - float(r["truth"])) for r in final))
print("Flips", Counter((r["true_flip"], r["estimated_flip"]) for r in final))
