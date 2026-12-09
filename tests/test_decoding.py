"""The decoders reproduce the implementation behind the paper's tables, step for step.

tests/original_outputs.json holds, for 245 canvases of two deterministic mock models (tests/mock_model.py), a digest of
the committed canvas plus the number of forward passes and commits produced by the original implementation of each
decoder (SRD with the paper setting, global decoding with tau = 0.9, block decoding with block 32 and tau = 0.9).
This test runs srd/decoding.py on the same canvases and requires identical results. CPU only, no model weights:

    python -m pytest tests          (or: python tests/test_decoding.py)
"""
import hashlib
import json
import os
import sys
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)
warnings.filterwarnings("ignore")  # autocast warns that CUDA is unavailable on a CPU-only machine

from mock_model import CASES, FAR_CASES, FarMock, MockModel  # noqa: E402
from srd import decoding  # noqa: E402


def digest(result):
    canvas, nfe, ncommit = result
    return dict(sha1=hashlib.sha1(",".join(str(int(t)) for t in canvas).encode()).hexdigest(),
                nfe=int(nfe), n_commit=int(ncommit))


def _check(cls, cases, prefix):
    expected = json.load(open(os.path.join(HERE, "original_outputs.json")))
    for length, seed in cases:
        m = cls(length, seed)
        got = {name: digest(fn(m, m.prompt(), length, m.mask, m.eos)) for name, fn in decoding.DECODERS.items()}
        assert got == expected[f"{prefix}{length}/{seed}"], (prefix, length, seed)


def test_matches_original():
    _check(MockModel, CASES, "")


def test_fallback_searches_frontier_window_first():
    # canvases on which the frontier-window fallback and a search over all masked positions pick different positions
    _check(FarMock, FAR_CASES, "far/")


if __name__ == "__main__":
    test_matches_original()
    test_fallback_searches_frontier_window_first()
    print(f"srd, global and block decoding match the original implementation on {len(CASES) + len(FAR_CASES)} canvases")
