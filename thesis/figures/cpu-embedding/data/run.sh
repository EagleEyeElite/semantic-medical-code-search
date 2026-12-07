#!/usr/bin/env bash
# Query-embedding latency without a GPU (one CPU thread) next to the local GPU.
#
#   scripts/run.sh [--env prod] [--threads 1] [--cpu-only] [--out DIR]
#
# --out DIR: also write DIR/env.json (machine, pins, versions) and DIR/latency.jsonl
# (raw times per model and device).
#
# Models: values/<env>.yaml rerank.embedModels. Weights: the local model
# cache (dev/dev-stack.sh up fetches them). Python: rerank-service's venv
# (torch, sentence-transformers, core-lib). Prints a markdown table.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)                     # deployment/deployment
py=${PYTHON:-$repo/../rerank-service/.venv/bin/python}
env=prod threads=1 gpu=1 out=
while [ $# -gt 0 ]; do
  case $1 in
    --env) env=$2; shift 2 ;;
    --threads) threads=$2; shift 2 ;;
    --cpu-only) gpu=0; shift ;;
    --out) out=$2; shift 2 ;;
    *) echo "unknown option $1" >&2; exit 2 ;;
  esac
done
models=$(grep -E '^\s*embedModels:' "$repo/values/$env.yaml" | sed 's/.*embedModels:\s*//; s/[",]/ /g')
[ -n "$models" ] || { echo "no rerank.embedModels in values/$env.yaml" >&2; exit 1; }

# Thread caps: one torch thread is not enough on a 384-core node; BLAS/OMP
# pools would still spread, and OpenBLAS crashes uncapped here.
export OMP_NUM_THREADS=$threads MKL_NUM_THREADS=$threads OPENBLAS_NUM_THREADS=$threads
export HF_HUB_OFFLINE=1 TRANSFORMERS_VERBOSITY=error
n=$(nproc --all)                                         # --all: nproc honours OMP_NUM_THREADS
cores=$(( n - threads ))-$(( n - 1 ))                    # the last cores: least likely busy

json=()
if [ -n "$out" ]; then
  mkdir -p "$out"; : > "$out/latency.jsonl"; json=(--json "$out/latency.jsonl")
  "$py" - "$env" "$threads" "$cores" "$(git -C "$repo" rev-parse HEAD)" "$(git -C "$repo" status --porcelain | wc -l)" $models > "$out/env.json" <<'PY2'
import json, platform, socket, subprocess, sys, datetime, torch, sentence_transformers
env, threads, cores, commit, dirty, *models = sys.argv[1:]
cpu = next(l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name"))
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                     capture_output=True, text=True).stdout.strip().splitlines()
print(json.dumps({
    "taken": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "host": socket.gethostname(), "cpu": cpu, "cpu_threads": threads, "cpu_cores_pinned": cores,
    "gpu": gpu, "torch": torch.__version__, "cuda": torch.version.cuda,
    "sentence_transformers": sentence_transformers.__version__, "python": platform.python_version(),
    "env": env, "models": models, "deployment_commit": commit, "deployment_dirty_files": int(dirty),
}, indent=1))
PY2
fi
echo "| model | device | p50 ms | p95 ms | query template |"
echo "|---|---|---|---|---|"
CUDA_VISIBLE_DEVICES= taskset -c "$cores" "$py" "$here/embed_latency.py" cpu $models --threads "$threads" "${json[@]}"
if [ "$gpu" = 1 ]; then
  "$py" "$here/embed_latency.py" cuda $models "${json[@]}"
fi
