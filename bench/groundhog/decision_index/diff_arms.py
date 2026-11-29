"""Per-benchmark BF16 vs INT8 comparison of two scored Decision Index runs: index values and decision flips.
usage: diff_arms.py SUITE_DIR RUN_A RUN_B"""
import collections, json, sys
from pathlib import Path

from decision_index.scoring.report import load_results
from decision_index.suite.io import Suite

suite, A, B = Suite(sys.argv[1], "0.3"), Path(sys.argv[2]), Path(sys.argv[3])
ra, rb = load_results(A / "results.jsonl"), load_results(B / "results.jsonl")
sa, sb = json.loads((A / "scores.json").read_text()), json.loads((B / "scores.json").read_text())


def top(ans):
    p = ans.get("probabilities") or {}
    return max(p, key=p.get) if p else None, p


name, flips, n, dp, status = {}, collections.Counter(), collections.Counter(), collections.defaultdict(float), collections.Counter()
for row in suite.rows(apply_exclusions=True):
    e = row["_evaluation"]; c = e["catalog_id"]; name[c] = e["dataset"]
    x, y = ra.get(e["run_id"]), rb.get(e["run_id"])
    if not x or not y:
        status[(c, "missing")] += 1; continue
    if x["status"] != "ok" or y["status"] != "ok":
        status[(c, f"{x['status']}/{y['status']}")] += 1; continue
    for q, ax in x["response"]["answers"].items():
        ay = y["response"]["answers"].get(q)
        if ay is None:
            continue
        (tx, px), (ty, py) = top(ax), top(ay)
        n[c] += 1; flips[c] += tx != ty
        dp[c] += sum(abs(px.get(k, 0) - py.get(k, 0)) for k in px) / max(1, len(px))
print(f"public index: A {sa['decision_index']}  B {sb['decision_index']}  (raw {sa['raw_index']} / {sb['raw_index']})")
for aa, ab in zip(sa["areas"], sb["areas"]):
    print(f"area {aa['id']}: {100*aa['skill']:.2f} / {100*ab['skill']:.2f}")
print("| id | benchmark | in index | A skill | B skill | A raw | B raw | decisions | flips | mean abs dp |")
print("|---|---|---|---:|---:|---:|---:|---:|---:|---:|")
tf = tn = 0
for c in sorted(name):
    ia, ib = sa["index_benchmarks"].get(str(c), {}), sb["index_benchmarks"].get(str(c), {})
    f = lambda v: "" if v is None else f"{100*v:.2f}"
    tf += flips[c]; tn += n[c]
    print(f"| {c} | {name[c]} | {ia.get('in_index', False)} | {f(ia.get('skill'))} | {f(ib.get('skill'))} | {f(ia.get('raw'))} | {f(ib.get('raw'))} | {n[c]} | {100*flips[c]/max(1,n[c]):.2f}% | {dp[c]/max(1,n[c]):.4f} |")
print(f"all: {tn} decisions, {tf} flips ({100*tf/max(1,tn):.2f}%)")
print("status counts A/B:", sa["counts"], sb["counts"])
print("not both ok:", {f"{name[c]}:{s}": v for (c, s), v in sorted(status.items())})
print("latency A", sa["latency_ms"], "B", sb["latency_ms"])
