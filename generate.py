"""Decode one benchmark with one strategy at one preset generation length.

    python generate.py --model llada-instruct --method srd --bench ifeval --length 1024
    python generate.py --model dream-instruct --method block --bench collie --length 512 --shard 0/4

Writes one JSON record per prompt to runs/<model>/<bench>.<method>.<length>.jsonl (or --out). Reruns skip prompts
that are already in the file, so an interrupted run resumes where it stopped. Decoding is greedy, so every run is
deterministic. Score the files with evaluate.py.
"""
import argparse
import json
import os
import time

import torch

import benchmarks
from srd import decoding, models


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help=f"preset ({', '.join(models.MODELS)}) or a local path")
    ap.add_argument("--method", choices=sorted(decoding.DECODERS), required=True)
    ap.add_argument("--bench", choices=benchmarks.NAMES, required=True)
    ap.add_argument("--length", type=int, required=True, help="preset generation length (256, 512, 1024 in the paper)")
    ap.add_argument("--limit", type=int, default=0, help="only the first N prompts")
    ap.add_argument("--shard", default="", help="i/n: decode every n-th prompt starting at i")
    ap.add_argument("--out", default="")
    ap.add_argument("--mask_id", type=int, help="for a local path: the [MASK] token id")
    ap.add_argument("--shift", type=int, choices=[0, 1], help="for a local path: 1 if the model shifts logits (Dream)")
    ap.add_argument("--srd_config", default="{}", help='JSON overrides of srd.decoding.SRD_CONFIG, e.g. \'{"S": 16}\'')
    a = ap.parse_args()

    model, tok, spec = models.load(a.model, a.mask_id, None if a.shift is None else bool(a.shift))
    records = benchmarks.load(a.bench, a.limit or None)
    tag = os.path.basename(a.model.rstrip("/"))
    out = a.out or os.path.join("runs", tag, f"{a.bench}.{a.method}.{a.length}.jsonl")
    if a.shard:
        i, n = map(int, a.shard.split("/"))
        out = out.replace(".jsonl", f".s{i}of{n}.jsonl")
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    done = set()
    if os.path.exists(out):
        with open(out) as f:
            done = {json.loads(line)["task_id"] for line in f if line.strip()}

    decode = decoding.DECODERS[a.method]
    kwargs = dict(shift=spec["shift"])
    if a.method == "srd":
        kwargs["config"] = json.loads(a.srd_config)
    todo = [j for j in range(len(records)) if j not in done]
    if a.shard:
        todo = [j for j in todo if j % n == i]
    print(f"[generate] {tag} {a.method} {a.bench} length={a.length}: {len(todo)} prompts -> {out}", flush=True)
    t0 = time.time()
    with torch.no_grad(), open(out, "a") as f:
        for k, j in enumerate(todo):
            ids = models.prompt_ids(tok, records[j]["question"])
            canvas, nfe, ncommit = decode(model, ids, a.length, spec["mask_id"], spec["eos"], **kwargs)
            rec = dict(task_id=j, benchmark=a.bench, model=tag, method=a.method, length=a.length,
                       question=records[j]["question"], response=models.response_text(tok, canvas),
                       nfe=int(nfe), n_commit=int(ncommit))
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            if (k + 1) % 10 == 0 or k + 1 == len(todo):
                print(f"[generate] {k + 1}/{len(todo)} done, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
