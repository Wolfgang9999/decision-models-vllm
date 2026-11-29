#!/usr/bin/env bash
# Jev Decision Index 0.3 public suite against one or more /v1/systemone servers, then score and compare.
#
#   KIT=/path/to/decision-index  ./run_suite.sh OUT_DIR NAME=URL [NAME=URL ...]
#
# KIT is a checkout of github.com/apolinario/decision-index with the suite built and imported (see README.md);
# its Python must be on PATH as `python` (or set PY). Each arm runs the kit's stock runner and http engine in K
# parallel shards (default 32), so a server with --max-num-seqs 64 stays busy. Arms run at the same time.
set -uo pipefail
mkdir -p "$1"; OUT=$(cd "$1" && pwd); shift; HERE=$(cd "$(dirname "$0")" && pwd); K=${K:-32}; PY=${PY:-python}; SUITE=$KIT/suite-0.3
names=()
for arm in "$@"; do
  name=${arm%%=*}; url=${arm#*=}; names+=("$name")
  (cd "$KIT" && PYTHONPATH="$KIT" $PY "$HERE/shard_run.py" "$SUITE" "$url" groundhog-1 "$OUT/$name" "$K" > "$OUT/$name.log" 2>&1) &
done
wait
for name in "${names[@]}"; do
  (cd "$KIT" && $PY -m decision_index score --results "$OUT/$name/results.jsonl" --suite-dir "$SUITE" --engine "$name")
done
if [ ${#names[@]} -ge 2 ]; then
  (cd "$KIT" && PYTHONPATH="$KIT" $PY "$HERE/diff_arms.py" "$SUITE" "$OUT/${names[0]}" "$OUT/${names[1]}") | tee "$OUT/diff.md"
fi
