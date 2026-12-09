"""A deterministic stand-in for a masked diffusion language model (CPU, no weights).

It mimics the behaviour that matters for the decoders: content becomes confident once its left context is filled,
the tail predicts EOS with confidence rising toward the canvas end, and a committed EOS raises the EOS logits of its
left neighbours. Logits are a pure function of the canvas, so two decoders that reach the same state see the same
predictions.
"""
import types

import numpy as np
import torch


class MockModel:
    def __init__(self, length, seed, vocab=40, eos=1, prompt_len=4):
        r = np.random.default_rng(seed)
        self.V, self.eos, self.p, self.GEN = vocab, eos, prompt_len, length
        self.mask = vocab - 1
        self.T = int(r.integers(max(2, length // 6), length + 1))   # true end: EOS from T on (T = length: no tail)
        self.tgt = r.integers(2, vocab - 1, length)
        self.base = r.normal(0, 0.6, (length, vocab))
        self.base[:, self.mask] = -1e4
        self.salt = int(r.integers(1, 2**31 - 1))
        self.k = r.uniform(1.2, 2.0)
        self.e_slope = r.uniform(4.5, 7.5)
        self.cont = r.uniform(0.6, 1.4)

    def prompt(self):
        return torch.tensor([[2, 3, 4, 5][:self.p]], dtype=torch.long)

    def __call__(self, x):
        p, G = self.p, self.GEN
        resp = x[0, p:].cpu().numpy()
        cm = resp != self.mask
        ceos = cm & (resp == self.eos)
        lg = self.base.copy()
        j = np.arange(G)
        left = np.concatenate([np.ones(4, bool), cm])                       # the prompt counts as filled context
        s_left = sum(left[3 - k + j] for k in range(4))                     # filled among j-4..j-1
        last = np.maximum.accumulate(np.where(np.concatenate([[True], cm]), np.arange(G + 1), -1))[:-1]
        dl = j - (last - 1)                                                 # distance to the nearest filled on the left
        nc = int(cm.sum())
        noise = ((j * 2654435761 + nc * 40503 + self.salt) % 1000) / 1000.0 - 0.5
        contag = np.array([ceos[i + 1:i + 7].sum() for i in range(G)], float)
        content = j < self.T
        lg[j[content], self.tgt[content]] += 1.5 + self.k * s_left[content] - 0.2 * dl[content] + noise[content]
        lg[:, self.eos] += (np.where(content, -1.0 + 0.004 * j, 1.0 + self.e_slope * j / G)
                            + self.cont * contag + 0.5 * noise)
        full = np.zeros((1, p + G, self.V), np.float32)
        full[0, p:] = lg
        return types.SimpleNamespace(logits=torch.from_numpy(full))


CASES = [(length, seed) for length in (32, 64, 128, 256) for seed in range(60 if length < 256 else 25)]


class FarMock:
    """Separates SRD's frontier-window fallback from a search over all masked positions: the 8 positions right of
    the frontier are unsure (top probability about 0.3), positions 9 to 11 are surer (about 0.8, still under tau),
    so a stuck step picks a different position under the two rules. Each prediction depends on whether its left
    neighbour is already committed, so the commit order shows in the final canvas. Positions from T on predict EOS."""

    def __init__(self, length, seed, vocab=40, eos=1, prompt_len=4):
        r = np.random.default_rng(1000 + seed)
        self.V, self.eos, self.p, self.GEN = vocab, eos, prompt_len, length
        self.mask = vocab - 1
        self.T = int(r.integers(length // 2, length + 1))
        self.tgt = r.integers(2, vocab - 1, length)
        self.tgt_open = r.integers(2, vocab - 1, length)        # prediction while the left neighbour is masked
        self.jitter = r.uniform(-0.3, 0.3, length)

    def prompt(self):
        return torch.tensor([[2, 3, 4, 5][:self.p]], dtype=torch.long)

    def __call__(self, x):
        p, G = self.p, self.GEN
        resp = x[0, p:].cpu().numpy()
        masked = np.where(resp == self.mask)[0]
        frontier = int(masked[0]) if len(masked) else G
        lg = np.zeros((G, self.V))
        for j in range(G):
            d = j - frontier
            a = 5.0 if 9 <= d <= 11 else 2.8 if d < 9 else 3.5
            left_done = j == 0 or resp[j - 1] != self.mask
            tok = self.eos if j >= self.T else (self.tgt[j] if left_done else self.tgt_open[j])
            lg[j, tok] = a + self.jitter[j]
        lg[:, self.mask] = -1e4
        full = np.zeros((1, p + G, self.V), np.float32)
        full[0, p:] = lg
        return types.SimpleNamespace(logits=torch.from_numpy(full))


FAR_CASES = [(length, seed) for length in (32, 64) for seed in range(20)]
