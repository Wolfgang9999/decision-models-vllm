"""Turn build_bev_inputs.py output into /v1/systemone request bodies for one state bucket.
python to_payloads.py IN_DIR OUT.jsonl [--bucket ref]"""
import argparse, json
from pathlib import Path
ap = argparse.ArgumentParser(); ap.add_argument("inp", type=Path); ap.add_argument("out", type=Path); ap.add_argument("--bucket", default="ref")
a = ap.parse_args()
states = {s["case_id"]: s for s in map(json.loads, (a.inp / "states.jsonl").read_text().splitlines()) if s["bucket"] == a.bucket}
with a.out.open("w") as f:
    for p in map(json.loads, (a.inp / "payloads.jsonl").read_text().splitlines()):
        s = states[p["case_id"]]
        body = {"state": {"conversation": s["conversation"], "documents": s["documents"]}, "questions": p["body"]["questions"]}
        f.write(json.dumps({"case_id": p["case_id"], "question_count": p["question_count"], "body": body}, ensure_ascii=False) + "\n")
print("wrote", a.out)
