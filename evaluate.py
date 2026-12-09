"""Score generation files: accuracy, degeneration rate, information density, NFE and TPF.

    python evaluate.py runs/llada-instruct/ifeval.*.1024.jsonl
    python evaluate.py runs/llada-instruct/ifeval.block.1024.jsonl --reference runs/llada-instruct/ifeval.srd.1024.jsonl

Shards (*.sNofM.jsonl) of the same run are merged by task_id. With --reference, each file is also compared with
the reference run prompt by prompt: the difference (reference minus file) in accuracy and degeneration, with a
paired bootstrap 95% confidence interval over prompts (10,000 resamples, seed 0), as in the paper's Appendix K.
"""
import argparse
import glob
import json
import re
from collections import defaultdict

import numpy as np

import benchmarks
from srd.degeneration import information_density, is_degenerate


def read_runs(paths):
    """Group records by run (the file name without its shard suffix), keyed by task_id."""
    runs = defaultdict(dict)
    for pattern in paths:
        for path in sorted(glob.glob(pattern)) or [pattern]:
            run = re.sub(r"\.s\d+of\d+(?=\.jsonl$)", "", path)
            with open(path) as f:
                for line in f:
                    if line.strip():
                        r = json.loads(line)
                        runs[run][r["task_id"]] = r
    return runs


def score(records):
    bench = next(iter(records.values()))["benchmark"]
    data = benchmarks.load(bench)
    out = {}
    for j, r in records.items():
        text = r["response"]
        out[j] = dict(correct=benchmarks.is_correct(bench, text, data[j]), degenerate=is_degenerate(text),
                      density=information_density(text), nfe=r["nfe"], n_commit=r["n_commit"])
    return out


def bootstrap(diff, n_boot=10_000, seed=0):
    idx = np.random.default_rng(seed).integers(0, len(diff), size=(n_boot, len(diff)))
    means = diff[idx].mean(1)
    return np.percentile(means, 2.5), np.percentile(means, 97.5)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="+")
    ap.add_argument("--reference", default="")
    a = ap.parse_args()

    ref = None
    if a.reference:
        ref_runs = read_runs([a.reference])
        ref = score(next(iter(ref_runs.values())))
    print(f"{'run':52s} {'n':>4s} {'acc%':>6s} {'degen%':>7s} {'density':>8s} {'NFE':>5s} {'TPF':>5s}")
    for run, records in read_runs(a.files).items():
        s = score(records)
        v = list(s.values())
        acc = 100 * np.mean([x["correct"] for x in v])
        deg = 100 * np.mean([x["degenerate"] for x in v])
        dens = np.mean([x["density"] for x in v])
        nfe = np.mean([x["nfe"] for x in v])
        tpf = sum(x["n_commit"] for x in v) / max(sum(x["nfe"] for x in v), 1)
        print(f"{run:52s} {len(v):4d} {acc:6.1f} {deg:7.1f} {dens:8.2f} {nfe:5.0f} {tpf:5.1f}")
        if ref is not None:
            common = sorted(set(ref) & set(s))
            for key, name in (("correct", "accuracy"), ("degenerate", "degeneration")):
                d = 100 * np.array([float(ref[j][key]) - float(s[j][key]) for j in common])
                lo, hi = bootstrap(d)
                print(f"    reference minus this run, {name}: {d.mean():+.1f} points [{lo:+.1f}, {hi:+.1f}]")


if __name__ == "__main__":
    main()
