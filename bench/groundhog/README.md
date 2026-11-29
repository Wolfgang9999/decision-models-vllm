# groundhog-1 benchmarks

Scripts behind the groundhog-1 numbers in the top-level README and in the
[groundhog-1-W8A8 card](https://huggingface.co/divg07/groundhog-1-W8A8). Every input is built from public data.

| Script | What it does |
| --- | --- |
| `../build_bev_inputs.py` | 64 benchmark cases from the public [BEV Decision Mix](https://huggingface.co/datasets/avbiswas/bev-decision) test split: dataset states joined into ~13.2k-token states, 11 questions each |
| `to_payloads.py` | turns those cases into `POST /v1/systemone` bodies for one state size (default: the ~13.2k-token one) |
| `bench_decide.py` | speed sweep: all 64 requests at each concurrency, a fresh nonce per window so every state is cold; decisions/s, p50, p95 |
| `bev_accuracy.py` | gold-label accuracy and Brier score on a stratified BEV test sample (2,136 states, 4,015 questions) |
| `decision_index/` | the Jev Decision Index 0.3 public suite through the kit's own runner, in parallel shards, scored by the kit |

## Speed (decisions/s and latency)

Start a server (see the top-level README for the three ways to serve groundhog-1), then:

```bash
pip install pandas pyarrow tokenizers httpx
python -I ../build_bev_inputs.py bev --cases 64 --seed 0
python -I to_payloads.py bev payloads_ref.jsonl
# one warm-up pass first: the first requests after a server start compile Triton kernels (~15% slower)
python -I bench_decide.py http://127.0.0.1:8000 groundhog-1 out/warm --label warm --levels 1 --payloads payloads_ref.jsonl
python -I bench_decide.py http://127.0.0.1:8000 groundhog-1 out/run  --label run --levels 1 2 4 8 16 --payloads payloads_ref.jsonl
```

`out/run/summary.jsonl` has one row per concurrency (requests/s, decisions/s, p50/p90/p95 latency, errors).

## Accuracy on BEV

```bash
python -I bev_accuracy.py build bev_sample.jsonl --states 2000 --seed 0
python -I bev_accuracy.py run http://127.0.0.1:8000 groundhog-1 bev_sample.jsonl out/bev.jsonl --label run
BEV_SAMPLE=bev_sample.jsonl python -I bev_accuracy.py score out/bev.jsonl
```

## Jev Decision Index 0.3, public suite

1. Build the suite with the kit ([apolinario/decision-index](https://github.com/apolinario/decision-index), tested at
   `25c6ec7`). It downloads about 8 GB, needs about 20 GB of disk and runs for about an hour on one CPU core. Accept the
   [HLE](https://huggingface.co/datasets/cais/hle) terms on the Hub first and export `HF_TOKEN`.

   ```bash
   git clone https://github.com/apolinario/decision-index && cd decision-index && git checkout 25c6ec7
   # Current kit main no longer rebuilds the frozen SGD rows byte for byte (kit issue #274): revert 2d7791c's one line
   sed -i 's/"history": list(history), "service": service/"history": history, "service": service/' \
       decision_index/suite/build/adapters_mechanical.py
   python3.12 -m venv venv && venv/bin/pip install -e ".[rebuild]"
   HF_HUB_DISABLE_XET=1 venv/bin/python -m decision_index suite rebuild --work work
   venv/bin/python -m decision_index suite import \
     --rows work/artifacts/benchmark-suite/release-v2-rebuilt/selected-rows.jsonl.gz \
     --added-rows work/artifacts/benchmark-suite/release-v2-rebuilt/added-rows.jsonl.gz \
     --gsm8k-rows work/artifacts/benchmark-suite/release-v3-rebuilt/gsm8k-rows.jsonl.gz
   ```

   `suite import` refuses files whose hashes differ from the board's frozen suite. SGD is shown on the board but not
   counted in the index, so the revert changes no index value.

2. Run one or two servers through it (two are compared question by question):

   ```bash
   KIT=$PWD PY=$PWD/venv/bin/python ../decision-models-vllm/bench/groundhog/decision_index/run_suite.sh runs \
     bf16=http://127.0.0.1:8000 int8=http://127.0.0.1:8001
   ```

   Each arm is the kit's stock `http` engine and runner, split into 32 shards by a hash of the request id (`K=32`), so
   a server with `--max-num-seqs 64` stays busy; the shard results are concatenated and scored once with the kit's
   `score`. On one A100 80GB per arm, the 140,178 scored requests take about two hours. `runs/<arm>/scores.json` has
   the public index, `runs/diff.md` the per-benchmark comparison and the share of decisions that change their top
   option.

Our results are in `../../results/groundhog-a100/`.
