"""Suppress-Release Decoding (SRD) and the two standard confidence-based decoding rules.

All three decoders share one loop: run the model on the canvas, read each masked position's greedy prediction and
its confidence (the top probability), commit every position whose (rescaled) confidence clears a threshold, and
stop once the first committed EOS has every position before it committed. They differ only in which positions may
commit at a step.

    global decoding   any masked position whose confidence exceeds tau
    block decoding    only positions in the current fixed block of width B, left to right
    SRD               any masked position whose confidence times the field f(d, rho) exceeds tau

The SRD field (paper, Equation 3) multiplies the confidence at distance d to the right of the frontier F:

    f(d, rho) = g0(rho) + (1 - g0(rho)) / (1 + (d / h(rho))^P)       suppression (Butterworth) plus release
    h(rho)    = S + max(0, E - F + delta) * rho^q                     the suppression horizon widens with progress
    g0(rho)   = 1 / (1 + exp(-kappa * (rho - rho_c)))                  the release opens near the end
    rho       = min(1, F / E)                                          progress toward the estimated end

E is the model's own end estimate (Equation 2): the leftmost masked position whose masked suffix is at least a
fraction theta predicted EOS. When no position clears tau, SRD commits the best non-EOS position among the eight
leftmost masked positions (or among all masked positions if those eight all predict EOS), so a stuck step moves the
content forward and never forces termination.

These functions reproduce the decoders behind the paper's tables step for step: tests/test_decoding.py checks the
committed canvas, the number of forward passes and the number of commits against the original implementation.
"""
import numpy as np
import torch

SRD_CONFIG = dict(tau=0.9, S=12.0, P=6.0, theta=0.6, delta=4.0, q=4.0, kappa=20.0, rho_c=0.7, fallback_window=8)


def _predict(model, x, prompt_len, shift):
    """Greedy prediction and its probability at every canvas position (bf16 forward, fp32 softmax)."""
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits = model(x).logits
    if shift:  # Dream predicts position i from the hidden state at i - 1, as its official sampler does
        logits = torch.cat([logits[:, :1], logits[:, :-1]], 1)
    probs = torch.softmax(logits[0, prompt_len:].float(), -1)
    return probs.max(-1).values.cpu().numpy(), probs.argmax(-1).cpu().numpy()


def end_estimate(is_eos, committed, length, theta):
    """Equation 2: the leftmost masked position j whose masked suffix is at least theta predicted EOS."""
    end = length
    count = total = 0
    for i in np.where(~committed)[0][::-1]:
        total += 1
        count += int(is_eos[i])
        if count / total >= theta:
            end = int(i)
    return end


def _finished(x, prompt_len, committed, eos):
    """Stop once the first committed EOS has every position before it committed."""
    eos_pos = np.where(committed & (x[0, prompt_len:].cpu().numpy() == eos))[0]
    return bool(len(eos_pos)) and bool(committed[:eos_pos[0]].all())


def _canvas(prompt_ids, length, mask_id):
    mask = torch.full((1, length), mask_id, device=prompt_ids.device, dtype=torch.long)
    return torch.cat([prompt_ids, mask], 1)


def srd(model, prompt_ids, length, mask_id, eos, config=None, shift=False):
    """Suppress-Release Decoding. Returns (canvas token ids, forward passes, commits)."""
    c = dict(SRD_CONFIG)
    c.update(config or {})
    tau, S, P, theta = c["tau"], float(c["S"]), float(c["P"]), c["theta"]
    delta, q, kappa, rho_c = c["delta"], c["q"], c["kappa"], c["rho_c"]
    p = prompt_ids.shape[1]
    x = _canvas(prompt_ids, length, mask_id)
    committed = np.zeros(length, bool)
    pos = np.arange(length, dtype=float)
    nfe = ncommit = 0
    while (~committed).any() and nfe < 2 * length:
        conf, pred = _predict(model, x, p, shift)
        nfe += 1
        is_eos = pred == eos
        masked = np.where(~committed)[0]
        frontier = float(masked[0])
        d = np.maximum(0.0, pos - frontier)
        end = end_estimate(is_eos, committed, length, theta)
        rho = min(1.0, frontier / max(end, 1))
        h = S + max(0.0, end - frontier + delta) * (rho ** q)
        field = 1.0 / (1.0 + (np.maximum(d, 1e-9) / max(h, 1e-9)) ** P)
        if kappa > 0:
            g0 = 1.0 / (1.0 + np.exp(-kappa * (rho - rho_c)))
            field = g0 + (1.0 - g0) * field
        eff = conf * field
        chosen = [int(i) for i in masked if eff[i] > tau]
        if not chosen:  # stuck step: best non-EOS position, frontier window first
            ok = [int(i) for i in masked[:c["fallback_window"]] if eff[i] > 0 and not is_eos[i]]
            if not ok:
                ok = [int(i) for i in masked if eff[i] > 0 and not is_eos[i]]
            if not ok:  # every masked position predicts EOS: nothing left to write
                break
            chosen = [ok[int(np.argmax([eff[i] for i in ok]))]]
        for i in chosen:
            x[0, p + i] = int(pred[i])
            committed[i] = True
        ncommit += len(chosen)
        if _finished(x, p, committed, eos):
            break
    return x[0, p:].cpu().numpy(), nfe, ncommit


def global_decoding(model, prompt_ids, length, mask_id, eos, tau=0.9, shift=False):
    """Commit every masked position whose confidence exceeds tau, anywhere on the canvas; if none does, commit the
    single most confident masked position (EOS included)."""
    p = prompt_ids.shape[1]
    x = _canvas(prompt_ids, length, mask_id)
    committed = np.zeros(length, bool)
    nfe = ncommit = 0
    while (~committed).any() and nfe < length + 5:
        conf, pred = _predict(model, x, p, shift)
        nfe += 1
        masked = np.where(~committed)[0]
        chosen = masked[conf[masked] > tau]
        if len(chosen) == 0:
            chosen = np.array([int(masked[int(np.argmax(conf[masked]))])])
        for i in chosen:
            x[0, p + int(i)] = int(pred[int(i)])
            committed[int(i)] = True
        ncommit += len(chosen)
        if _finished(x, p, committed, eos):
            break
    return x[0, p:].cpu().numpy(), nfe, ncommit


def block_decoding(model, prompt_ids, length, mask_id, eos, block=32, tau=0.9, shift=False):
    """Commit masked positions above tau inside the current fixed block of width `block` (the block that holds the
    leftmost masked position); if none clears tau, commit the most confident position in that block."""
    p = prompt_ids.shape[1]
    x = _canvas(prompt_ids, length, mask_id)
    committed = np.zeros(length, bool)
    nfe = ncommit = 0
    while (~committed).any() and nfe < length + 5:
        conf, pred = _predict(model, x, p, shift)
        nfe += 1
        masked = np.where(~committed)[0]
        start = (int(masked[0]) // block) * block
        in_block = masked[(masked >= start) & (masked < start + block)]
        chosen = in_block[conf[in_block] > tau]
        if len(chosen) == 0:
            chosen = np.array([int(in_block[int(np.argmax(conf[in_block]))])])
        for i in chosen:
            x[0, p + int(i)] = int(pred[int(i)])
            committed[int(i)] = True
        ncommit += len(chosen)
        if _finished(x, p, committed, eos):
            break
    return x[0, p:].cpu().numpy(), nfe, ncommit


DECODERS = {"srd": srd, "global": global_decoding, "block": block_decoding}
