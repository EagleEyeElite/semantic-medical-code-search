"""One query string through each pinned embedder: latency on one device.

Run by run.sh (which pins the CPU run to one core); see ../README.md.

    embed_latency.py <cpu|cuda> <model@version>... [--threads N] [--runs N]
"""
import argparse
import json
import os
import statistics
import time

import torch
from sentence_transformers import SentenceTransformer
from semsearch_embedding.render import BEST

CACHE = os.path.expanduser(
    "~/.cache/gitlab-registry/models/semantic-search-deployment-model-registry-manifest")
QUERY = "akuter Myokardinfarkt mit ST-Hebung"

ap = argparse.ArgumentParser()
ap.add_argument("device", choices=["cpu", "cuda"])
ap.add_argument("models", nargs="+", help="model@version, as values/<env>.yaml rerank.embedModels")
ap.add_argument("--threads", type=int, default=1)
ap.add_argument("--runs", type=int, default=None)
ap.add_argument("--query", default=QUERY)
ap.add_argument("--json", default=None, help="append one JSON line per model (raw times) to this file")
args = ap.parse_args()

torch.set_num_threads(args.threads)
runs = args.runs or (30 if args.device == "cpu" else 100)

for spec in args.models:
    name, version = spec.split("@")
    path = os.path.join(CACHE, name, f"v{version}")
    if not os.path.isdir(path):
        raise SystemExit(f"{path} missing: run dev/dev-stack.sh up once to fetch {spec}")
    # Each model's own query format, as the 'best' profile renders it.
    query_template = (BEST.models.get(name) or BEST.models["*"])[0]
    text = query_template.text.format(text=args.query)
    model = SentenceTransformer(path, device=args.device)
    for _ in range(5):  # warm-up
        model.encode([text])
    times = []
    for _ in range(runs):
        if args.device == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        model.encode([text])
        if args.device == "cuda":
            torch.cuda.synchronize()
        times.append((time.perf_counter() - t) * 1000)
    times.sort()
    label = f"cpu x{args.threads}" if args.device == "cpu" else torch.cuda.get_device_name(0)
    print(f"| {name} | {label} | {statistics.median(times):.1f} | "
          f"{times[int(0.95 * len(times)) - 1]:.1f} | {query_template.name} |", flush=True)
    if args.json:
        with open(args.json, "a") as f:
            f.write(json.dumps({
                "model": spec, "device": args.device, "device_name": label,
                "threads": args.threads if args.device == "cpu" else None,
                "query": args.query, "text": text, "template": query_template.name,
                "tokens": len(model.tokenizer(text)["input_ids"]),
                "warmup": 5, "runs": runs, "times_ms": times,
            }) + "\n")
    del model
