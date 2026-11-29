"""Gold-label accuracy of a decision server on the BEV Decision Mix test split (avbiswas/bev-decision).

Build the sample once:  python -I bev_accuracy.py build SAMPLE.jsonl [--states 2000] [--seed 0]
                        [--split train --exclude quant_meta.json]  (train split: temperature fitting)
Run it on a server:     python -I bev_accuracy.py run URL MODEL SAMPLE.jsonl OUT.jsonl --label TAG [--concurrency 16]
Score runs:             BEV_SAMPLE=SAMPLE.jsonl python -I bev_accuracy.py score OUT.jsonl [OUT2.jsonl ...]

The sample is stratified by domain (proportional, at least 40 states per domain). Labels are stripped before a
request is sent. Scores: accuracy (choice argmax, noul P(yes) >= 0.5, score argmax), Brier score over the options,
log loss of the gold option, and for score questions the mean absolute error of the expected level.
The split is public; a model trained on it would score high for that reason, so read it as a relative comparison.
"""
import argparse
import asyncio
import collections
import io
import json
import math
import random
import sys
import time
import urllib.request

URL = "https://huggingface.co/datasets/avbiswas/bev-decision/resolve/11ed9b5b879e7f9524e7c89c1037d498c54206f0/data/test.parquet"


def build(a):
    import pyarrow.parquet as pq
    url = URL.replace("/test.parquet", f"/{a.split}.parquet")
    table = pq.read_table(io.BytesIO(urllib.request.urlopen(url, timeout=300).read()))
    rows = table.to_pylist()
    exclude = set(json.load(open(a.exclude))["calib_rows"]) if a.exclude else set()
    by_domain = collections.defaultdict(list)
    for i, r in enumerate(rows):
        if i not in exclude:
            by_domain[r["domain"]].append(i)
    rng = random.Random(a.seed)
    total = len(rows)
    picked = []
    for d, idx in sorted(by_domain.items()):
        n = max(40, round(a.states * len(idx) / total))
        picked += [(d, i) for i in rng.sample(idx, min(n, len(idx)))]
    with open(a.sample, "w") as f:
        for d, i in picked:
            r = rows[i]
            f.write(json.dumps({"row": i, "domain": d, "state": r["state"],
                                "questions": json.loads(r["questions_json"])}, ensure_ascii=False) + "\n")
    print(f"{len(picked)} states, {sum(len(json.loads(rows[i]['questions_json'])) for _, i in picked)} questions")


async def run(a):
    import httpx
    sample = [json.loads(l) for l in open(a.sample)]
    sem = asyncio.Semaphore(a.concurrency)
    done = set()
    try:
        done = {json.loads(l)["row"] for l in open(a.out)}
    except FileNotFoundError:
        pass
    async with httpx.AsyncClient(verify=False, timeout=httpx.Timeout(900, connect=30)) as c:
        (await c.get(a.url + "/health")).raise_for_status()
        with open(a.out, "a") as out:
            async def one(s):
                qs = {k: {kk: vv for kk, vv in q.items() if kk != "label"} for k, q in s["questions"].items()}
                async with sem:
                    for attempt in range(3):
                        t = time.perf_counter()
                        try:
                            r = await c.post(a.url + "/v1/systemone",
                                             json={"model": a.model, "state": s["state"], "questions": qs})
                            if r.status_code == 200:
                                row = {"row": s["row"], "label": a.label, "s": time.perf_counter() - t,
                                       "answers": r.json()["answers"]}
                                break
                            row = {"row": s["row"], "label": a.label, "status": r.status_code, "error": r.text[:300]}
                        except Exception as e:
                            row = {"row": s["row"], "label": a.label, "error": f"{type(e).__name__}: {e}"}
                        await asyncio.sleep(2)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                out.flush()
            t0 = time.perf_counter()
            todo = [s for s in sample if s["row"] not in done]
            await asyncio.gather(*(one(s) for s in todo))
            print(json.dumps({"label": a.label, "states": len(todo), "wall_s": round(time.perf_counter() - t0, 1)}))


def probs_of(q, ans):
    if q["type"] == "noul":
        p = ans.get("noul")
        if p is None:
            p = (ans.get("probabilities") or {}).get("yes")
        return {True: p, False: 1 - p}
    pr = ans["probabilities"]
    if q["type"] == "score":
        return {int(k): v for k, v in pr.items()}
    return pr


def score(a):
    sample = {}
    import os
    path = os.environ.get("BEV_SAMPLE", "bev_sample.jsonl")
    for l in open(path):
        s = json.loads(l)
        sample[s["row"]] = s
    for out in a.outs:
        agg = collections.defaultdict(lambda: collections.Counter())
        sums = collections.defaultdict(float)
        errors = 0
        label = None
        for l in open(out):
            r = json.loads(l)
            label = r.get("label", label)
            if "answers" not in r:
                errors += 1
                continue
            s = sample[r["row"]]
            for k, q in s["questions"].items():
                ans = r["answers"].get(k)
                if ans is None:
                    errors += 1
                    continue
                p = probs_of(q, ans)
                gold = q["label"]
                pred = max(p, key=p.get)
                for key in (("all",), ("type", q["type"]), ("domain", s["domain"])):
                    agg[key]["n"] += 1
                    agg[key]["correct"] += pred == gold
                    sums[key + ("brier",)] += sum((v - (o == gold)) ** 2 for o, v in p.items())
                    sums[key + ("logloss",)] += -math.log(max(p.get(gold, 0.0), 1e-12))
                if q["type"] == "score":
                    exp = sum(int(o) * v for o, v in p.items())
                    sums[("score_mae",)] += abs(exp - gold)
                    agg[("score_mae",)]["n"] += 1
        def line(key):
            n = agg[key]["n"]
            return (f"acc {agg[key]['correct'] / n:.4f}  brier {sums[key + ('brier',)] / n:.4f}  "
                    f"logloss {sums[key + ('logloss',)] / n:.4f}  n={n}")
        print(f"== {label} ({out}): {line(('all',))}  errors={errors}  "
              f"score_mae={sums[('score_mae',)] / max(1, agg[('score_mae',)]['n']):.3f}")
        for t in ("choice", "noul", "score"):
            print(f"   {t:7} {line(('type', t))}")
        if a.domains:
            for key in sorted(k for k in agg if k[0] == "domain"):
                print(f"   {key[1][:38]:38} {line(key)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build"); b.add_argument("sample"); b.add_argument("--states", type=int, default=2000)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--split", default="test", choices=["test", "train"])
    b.add_argument("--exclude", help="quant_meta.json whose calib_rows are left out (train split)")
    r = sub.add_parser("run"); r.add_argument("url"); r.add_argument("model"); r.add_argument("sample")
    r.add_argument("out"); r.add_argument("--label", required=True); r.add_argument("--concurrency", type=int, default=16)
    s = sub.add_parser("score"); s.add_argument("outs", nargs="+"); s.add_argument("--domains", action="store_true")
    a = ap.parse_args()
    {"build": build, "run": lambda a: asyncio.run(run(a)), "score": score}[a.cmd](a)
