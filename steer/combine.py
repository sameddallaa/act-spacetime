import math

import torch

METHODS = ["sum", "mean", "orthogonal", "split_tp", "split_pt"]
ALIASES = {"a": "time", "b": "place", "split_ab": "split_tp", "split_ba": "split_pt", "mean_norm": "mean"}


def unit(v):
    return v / v.norm()


def random_like(v, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(v.shape, generator=g)


def combine(method, t, p, layer, alpha, norms, w=0.5, gap=4, wb=None, band=6):
    # t, p: [n_layers, d] first and second concept. returns hook edits [(layer, vec)]
    method = ALIASES.get(method, method)
    a, b = unit(t[layer]), unit(p[layer])
    s = alpha * norms[layer]
    if method == "time":
        return [(layer, s * a)]
    if method == "place":
        return [(layer, s * b)]
    if method == "sum":
        return [(layer, s * (a + b))]
    if method == "mean":
        return [(layer, s * unit(a + b))]
    if method == "orthogonal":
        return [(layer, s * (a + unit(b - (b @ a) * a)))]
    if method == "weighted":
        return [(layer, s * unit(w * a + (1 - w) * b))]
    if method == "grid":
        return [(layer, norms[layer] * (w * a + wb * b))]
    if method == "spread":
        lo = max(0, layer - band // 2)
        hi = min(len(norms) - 1, lo + band - 1)
        k = hi - lo + 1
        return [(l, alpha / math.sqrt(k) * norms[l] * unit(unit(t[l]) + unit(p[l]))) for l in range(lo, hi + 1)]
    if method == "split_tp":
        return [(layer - gap, alpha * norms[layer - gap] * unit(t[layer - gap])),
                (layer + gap, alpha * norms[layer + gap] * unit(p[layer + gap]))]
    if method == "split_pt":
        return [(layer - gap, alpha * norms[layer - gap] * unit(p[layer - gap])),
                (layer + gap, alpha * norms[layer + gap] * unit(t[layer + gap]))]
    raise ValueError(method)


def single(v, layer, alpha, norms):
    return [(layer, alpha * norms[layer] * unit(v[layer]))]
