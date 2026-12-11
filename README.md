# Suppress-Release Decoding (SRD)

Code for **Lost in the Canvas: Suppress-Release Decoding Against Length-Induced Degeneration in Diffusion Language
Models** (Yumo Fan, Zhiyun Jiang, Zhenzhong Lan, AAAI 2027). Extended version with appendix: [arXiv:2612.16437](https://arxiv.org/abs/2612.16437).

Masked diffusion language models decode by committing every token whose confidence clears a threshold. As the preset
generation length grows, open-ended outputs degrade: global decoding commits far-ahead EOS too early and truncates the
answer, while block decoding cannot place the EOS until every earlier block is written and pads the canvas with
repetition. SRD is a training-free fix that multiplies each token's confidence by a field over its distance from the
unmasked prefix and the decoding progress. Early on the field suppresses far-ahead positions. Near the model's own end
estimate it releases them, so the tail and its single EOS commit in parallel. One hyperparameter setting serves every
model, benchmark and generation length in the paper.

```
eff_i  = conf_i * f(d_i, rho)        commit every masked position with eff_i > tau
f      = g0 + (1 - g0) / (1 + (d / h)^P)
h      = S + max(0, E - F + delta) * rho^q
g0     = 1 / (1 + exp(-kappa * (rho - rho_c)))
rho    = min(1, F / E)
```

`F` is the leftmost masked position (the frontier), `d` the distance to it, and `E` the model's own end estimate: the
leftmost masked position whose masked suffix is at least a fraction `theta` predicted EOS. When nothing clears `tau`,
SRD commits the best non-EOS position among the eight leftmost masked positions, so a stuck step advances the content
and never forces termination.

## Install

```bash
pip install -r requirements.txt
```

The IFEval checker comes with `lm_eval`. The other three checkers live in their benchmarks' repositories:

```bash
git clone https://github.com/allenai/IFBench && export IFBENCH_DIR=$PWD/IFBench
git clone https://github.com/Junjie-Ye/MulDimIF && export MULDIMIF_DIR=$PWD/MulDimIF
pip install git+https://github.com/princeton-nlp/Collie
```

## Run

Decode a benchmark, then score it:

```bash
python generate.py --model llada-instruct --method srd --bench ifeval --length 1024
python generate.py --model llada-instruct --method block --bench ifeval --length 1024
python evaluate.py runs/llada-instruct/ifeval.*.1024.jsonl --reference runs/llada-instruct/ifeval.srd.1024.jsonl
```

- `--model`: `llada-instruct`, `llada-1.5`, `dream-instruct`, or a local checkpoint with `--mask_id` and `--shift`.
- `--method`: `srd`, `global` (threshold 0.9), `block` (block 32, threshold 0.9).
- `--bench`: `ifeval`, `ifbench`, `muldimif`, `collie`. `--length`: 256, 512, 1024 in the paper.
- `--shard i/n` splits a run across GPUs. Reruns resume where a run stopped.

`evaluate.py` reports accuracy (each benchmark's official checker, an empty output counts as a failure), the
degeneration rate, information density, NFE and TPF. With `--reference`, it adds per-prompt paired bootstrap 95%
confidence intervals.

Decoding is greedy, so each run is deterministic. SRD takes about 19 seconds per IFEval prompt at length 1024 on one
A100-80GB (the paper's Table A11), about three hours for the 541 prompts.

## Use SRD in your own loop

```python
from srd import srd
from srd.models import load, prompt_ids, response_text

model, tok, spec = load("llada-instruct")
ids = prompt_ids(tok, "Write a haiku about diffusion models.")
canvas, nfe, n_commit = srd(model, ids, 1024, spec["mask_id"], spec["eos"], shift=spec["shift"])
print(response_text(tok, canvas))
```

`srd(..., config={...})` overrides any of the paper setting in `srd.decoding.SRD_CONFIG`:

| tau | S | P | theta | delta | q | kappa | rho_c |
|---|---|---|---|---|---|---|---|
| 0.9 | 12 | 6 | 0.6 | 4 | 4 | 20 | 0.7 |

## Layout

```
srd/decoding.py       SRD, global decoding, block decoding
srd/models.py         model presets (mask id, Dream's logit shift), prompt formatting, response text
srd/degeneration.py   degeneration detectors and information density
benchmarks/           the exact prompt sets and order behind the paper's tables, plus their official checkers
generate.py           decode a benchmark
evaluate.py           score generation files
tests/                decoder equivalence test
```

## Tests

```bash
python tests/test_decoding.py
```

The decoders here are a clean rewrite of the research code that produced the paper's tables. The test runs them on
245 canvases of two deterministic mock models (CPU, no weights) and requires the same committed canvas, number of
forward passes and number of commits as the original implementation recorded on those canvases. One set of canvases
is built so that the stuck-step fallback picks a different position when it searches the frontier window than when
it searches every masked position, so the test pins that rule too.

## Benchmarks

`benchmarks/data` holds the prompt subsets the paper evaluates, in the order its tables use: IFEval (541,
google/IFEval), IFBench (300, allenai/IFBench), MulDimIF (500, Junjie-Ye/MulDimIF, 125 per difficulty), and COLLIE
(300, COLLIE-v1 paragraph and passage structures). Each file is a subset of its benchmark and keeps that benchmark's
license. Each COLLIE record stores its constraint object pickled with `dill`, which the COLLIE checker loads.

## Citation

```bibtex
@inproceedings{fan2027lost,
  title     = {Lost in the Canvas: Suppress-Release Decoding Against Length-Induced Degeneration in Diffusion Language Models},
  author    = {Fan, Yumo and Jiang, Zhiyun and Lan, Zhenzhong},
  booktitle = {Proceedings of the AAAI Conference on Artificial Intelligence},
  year      = {2027}
}
```

## License

MIT for the code in this repository. The benchmark subsets in `benchmarks/data` follow their original licenses.
