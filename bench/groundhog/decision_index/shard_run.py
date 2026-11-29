"""Run the Decision Index public suite (kit's own row selection, runner, http engine) in K parallel shards.
usage: shard_run.py SUITE_DIR BASE_URL MODEL OUT_DIR K [ROWS_FILE]
With ROWS_FILE, runs only those rows (same shard assignment, so a later full-suite run resumes past them).
Shard i keeps rows with crc32(run_id) % K == i; each shard is a stock kit `run` into OUT_DIR/shard-i (resumable).
Afterwards the shard results are concatenated into OUT_DIR/results.jsonl for `decision_index score`."""
import json, sys, zlib
from multiprocessing import Process
from pathlib import Path

from decision_index.engines import http as kit_http
from decision_index.runner import run
from decision_index.suite.io import Suite

# vLLM's /v1/systemone refuses an over-length prompt with "... exceeds max_model_len=N; nothing is truncated", which
# the kit's capacity markers do not list. Count it as unsupported (a declared capacity limit) rather than an error, so
# resumes do not retry it and the kit's "five failures without a success" guard does not stop a shard. Both statuses
# score as unanswered.
kit_http.CAPACITY_MARKERS = (*kit_http.CAPACITY_MARKERS, "exceeds max_model_len")

suite_dir, base_url, model, out, K = sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4]), int(sys.argv[5])
rows_file = sys.argv[6] if len(sys.argv) > 6 else None


def shard(i):
    if rows_file:
        paths, keep = [rows_file], lambda e: zlib.crc32(e["run_id"].encode()) % K == i
    else:
        suite = Suite(suite_dir, "0.3")
        paths, keep = suite.row_paths, lambda e: suite.in_edition(e) and zlib.crc32(e["run_id"].encode()) % K == i
    run("http", {"base_url": base_url, "model": model, "timeout": 900}, paths, out / f"shard-{i:02d}",
        compact=True, keep=keep, log=lambda s: None)


if __name__ == "__main__":
    ps = [Process(target=shard, args=(i,)) for i in range(K)]
    [p.start() for p in ps]
    [p.join() for p in ps]
    with open(out / "results.jsonl", "w") as f:
        for i in range(K):
            p = out / f"shard-{i:02d}" / "results.jsonl"
            if p.exists():
                f.write(p.read_text())
    print(json.dumps({"exit_codes": [p.exitcode for p in ps]}))
