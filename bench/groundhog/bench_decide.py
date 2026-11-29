"""Cold /v1/systemone sweep for one decision-model server.

python -I bench_decide.py URL MODEL OUT_DIR --label TAG [--levels 1 4 8 16 32] [--payloads payloads.jsonl] [--n 64]

Every window prepends a fresh nonce to each state, so no window reuses an earlier window's prefix cache.
Each window sends all payloads at the given concurrency; summary rows go to OUT_DIR/summary.jsonl and every
response to OUT_DIR/responses.jsonl. When URL/metrics answers (a local server), the window also reports prompt
tokens/s and the prefix-cache hit rate from vLLM's counters.
"""
import argparse
import asyncio
import copy
import json
import re
import statistics
import time
import uuid
from pathlib import Path

import httpx

COUNTERS = {"prompt_tokens": "vllm:prompt_tokens_total", "hits": "vllm:prefix_cache_hits_total",
            "queries": "vllm:prefix_cache_queries_total"}


def nonced(payloads, tag, model):
    out = []
    for p in payloads:
        q = copy.deepcopy(p)
        st = q["body"]["state"]
        q["body"]["state"] = {"run_nonce": f"{tag}-{p['case_id']}", **st} if isinstance(st, dict) else f"[{tag}] {st}"
        q["body"]["model"] = model
        out.append(q)
    return out


async def scrape(client, url):
    try:
        text = (await client.get(url + "/metrics", timeout=10)).text
    except Exception:
        return None
    out = {}
    for k, m in COUNTERS.items():
        vals = re.findall(rf"^{re.escape(m)}(?:{{[^}}]*}})? ([0-9.eE+-]+)$", text, re.M)
        if not vals:
            return None
        out[k] = sum(map(float, vals))
    return out


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * (len(xs) - 1) + 0.5))] if xs else None


async def one(client, url, p):
    row = {"case_id": p["case_id"], "question_count": len(p["body"]["questions"]), "start": time.time()}
    t = time.perf_counter()
    try:
        r = await client.post(url + "/v1/systemone", json=p["body"])
        row["status"] = r.status_code
        if r.status_code == 200:
            row["answers"] = r.json()["answers"]
        else:
            row["error"] = r.text[:500]
    except Exception as e:
        row.update(status=None, error=f"{type(e).__name__}: {e}")
    row["elapsed_s"] = time.perf_counter() - t
    row["ok"] = row.get("status") == 200 and len(row.get("answers") or {}) == row["question_count"]
    return row


async def main(a):
    payloads = [json.loads(l) for l in Path(a.payloads).read_text().splitlines()][: a.n]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    async with httpx.AsyncClient(verify=False, timeout=httpx.Timeout(1800, connect=30),
                                 limits=httpx.Limits(max_connections=256, max_keepalive_connections=0)) as client:
        (await client.get(a.url + "/health")).raise_for_status()
        for p in nonced(payloads[-2:], "warmup-" + uuid.uuid4().hex[:8], a.model):
            r = await one(client, a.url, p)
            print(json.dumps({"warmup": r["case_id"], "ok": r["ok"], "s": round(r["elapsed_s"], 2),
                              "error": r.get("error")}), flush=True)
            if not r["ok"]:
                raise SystemExit("warm-up failed")
        with (out / "responses.jsonl").open("a") as raw, (out / "summary.jsonl").open("a") as summ:
            for conc in a.levels:
                sem = asyncio.Semaphore(conc)
                batch = nonced(payloads, uuid.uuid4().hex[:12], a.model)

                async def run(p):
                    async with sem:
                        r = await one(client, a.url, p)
                        r.update(label=a.label, concurrency=conc)
                        raw.write(json.dumps(r, ensure_ascii=False) + "\n")
                        return r
                before = await scrape(client, a.url)
                w0 = time.perf_counter()
                rows = await asyncio.gather(*(run(p) for p in batch))
                wall = time.perf_counter() - w0
                after = await scrape(client, a.url)
                ok = [r for r in rows if r["ok"]]
                lat = [r["elapsed_s"] for r in ok]
                dec = sum(r["question_count"] for r in ok)
                s = {"label": a.label, "model": a.model, "concurrency": conc, "requests": len(rows), "ok": len(ok),
                     "errors": len(rows) - len(ok), "wall_s": round(wall, 2),
                     "decisions_per_s": round(dec / wall, 3), "requests_per_s": round(len(ok) / wall, 3),
                     "p50_s": round(pct(lat, .5), 3) if lat else None, "p95_s": round(pct(lat, .95), 3) if lat else None,
                     "mean_s": round(statistics.mean(lat), 3) if lat else None}
                if before and after:
                    d = {k: after[k] - before[k] for k in COUNTERS}
                    s["prompt_tokens_per_s"] = round(d["prompt_tokens"] / wall, 1)
                    s["prefix_hit_rate"] = round(d["hits"] / d["queries"], 3) if d["queries"] else None
                summ.write(json.dumps(s) + "\n")
                summ.flush()
                raw.flush()
                print(json.dumps(s), flush=True)
                if len(ok) < 0.9 * len(rows):
                    print(json.dumps({"stop": "over 10% errors", "sample_error": next(
                        (r.get("error") for r in rows if not r["ok"]), None)}), flush=True)
                    break


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("--label", required=True)
    ap.add_argument("--levels", type=int, nargs="+", default=[1, 4, 8, 16, 32])
    ap.add_argument("--payloads", default="payloads_ref.jsonl")
    ap.add_argument("--n", type=int, default=64)
    asyncio.run(main(ap.parse_args()))
