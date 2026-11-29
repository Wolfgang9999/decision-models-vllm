"""Regenerate overlay/ from a vLLM git checkout: every file under vllm/ that differs between the pinned nightly
commit and the branch carrying the open PRs.

python tools/make_overlay.py VLLM_REPO BASE_COMMIT HEAD_REF

overlay/vllm/... gets the HEAD_REF copy of each changed file; overlay/manifest.json records BASE_COMMIT and the
SHA256 of the base copy each file replaces (null for new files), which install_overlay.py checks before applying.
Deleted files are not supported (the overlay only adds or replaces).
"""
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

repo, base, head = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
out = Path(__file__).resolve().parent.parent / "overlay"


def git(*args, binary=False):
    r = subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)
    return r.stdout if binary else r.stdout.decode()


base = git("rev-parse", base).strip()
changes = [line.split("\t") for line in git("diff", "--name-status", base, head, "--", "vllm").splitlines()]
if bad := [c for c in changes if c[0] not in ("M", "A")]:
    sys.exit(f"unsupported changes (only modified/added files): {bad}")
shutil.rmtree(out, ignore_errors=True)
manifest = {"vllm_commit": base, "head": git("rev-parse", head).strip(), "base_sha256": {}}
for status, rel in changes:
    dst = out / rel
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(git("show", f"{head}:{rel}", binary=True))
    manifest["base_sha256"][rel] = None if status == "A" else hashlib.sha256(git("show", f"{base}:{rel}", binary=True)).hexdigest()
(out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(f"{len(changes)} files from {head} over {base[:12]}")
