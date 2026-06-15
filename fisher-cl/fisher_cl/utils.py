"""
utils.py -- flat parameter / gradient views and curvature-root estimation.

The paper treats theta in R^d as one flat vector; these helpers move between a
model's parameter list and that flat view, and produce the (d, k) curvature
roots B whose columns are per-example loss gradients (the square roots of the
Gauss-Newton / Fisher contribution B B^T).
"""

import torch
import torch.nn.functional as F


def flat_params(model):
    return torch.cat([p.detach().reshape(-1) for p in model.parameters()])


def num_params(model):
    return sum(p.numel() for p in model.parameters())


def flat_grads(model):
    out = []
    for p in model.parameters():
        g = p.grad if p.grad is not None else torch.zeros_like(p)
        out.append(g.reshape(-1))
    return torch.cat(out)


def set_flat_grads(model, vec):
    i = 0
    for p in model.parameters():
        n = p.numel()
        p.grad = vec[i:i + n].view_as(p).clone()
        i += n


@torch.no_grad()
def _flatten_grad_tuple(grads):
    return torch.cat([g.reshape(-1) for g in grads])


def fisher_roots(model, x, mode="true", max_examples=None):
    """Per-example curvature roots: returns B of shape (d, k).

    Column i is the gradient of the per-example cross-entropy loss.

    mode='true'      : label sampled from the model's predictive softmax
                       (true Fisher / Gauss-Newton -- the paper's default).
    mode='empirical' : label is the model's argmax (empirical Fisher; the paper
                       notes this is a poor curvature estimate, kunstner2019).
    """
    cols = []
    k = x.shape[0] if max_examples is None else min(max_examples, x.shape[0])
    for i in range(k):
        model.zero_grad(set_to_none=True)
        logits = model(x[i:i + 1])
        with torch.no_grad():
            probs = torch.softmax(logits.float(), dim=-1)
            if mode == "true":
                # Guard against a pathological row (a divergent batch can yield
                # non-finite logits); fall back to uniform so consolidation never
                # crashes the run.
                probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0,
                                         neginf=0.0).clamp_min(0.0)
                if not torch.isfinite(probs).all() or probs.sum() <= 0:
                    probs = torch.ones_like(probs) / probs.shape[-1]
                yi = torch.multinomial(probs, 1).reshape(-1)
            else:
                yi = probs.argmax(dim=-1)
        loss = F.cross_entropy(logits, yi)
        g = torch.autograd.grad(loss, list(model.parameters()))
        cols.append(_flatten_grad_tuple(g))
    model.zero_grad(set_to_none=True)
    return torch.stack(cols, dim=1)            # (d, k)


def task_grad(model, x, y):
    """Flat gradient of the mean task loss on a batch (used by OGD/ONG stores)."""
    model.zero_grad(set_to_none=True)
    loss = F.cross_entropy(model(x), y)
    loss.backward()
    g = flat_grads(model)
    model.zero_grad(set_to_none=True)
    return g
