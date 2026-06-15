"""
ogd.py -- Orthogonal Gradient Descent (farajtabar2020).

The hard-projection limit of the shared operator: store an orthonormal basis S
of old-task gradient directions and project every new update onto S's orthogonal
complement,  g <- g - S S^T g, so steps that would disturb past predictions are
removed.

Unlike the bounded-rank operator, OGD's store GROWS with the number of tasks
(state_bytes scales with the basis size) -- the memory contrast the paper draws.
"""

import torch

from .base import Strategy
from ..utils import flat_grads, set_flat_grads, num_params, task_grad


class OGD(Strategy):
    name = "ogd"

    def __init__(self, model, n_dirs_per_task=50, max_dirs=None, device="cpu"):
        self.d = num_params(model)
        self.n_dirs_per_task = int(n_dirs_per_task)
        self.max_dirs = max_dirs
        self.device = device
        self.S = torch.zeros(self.d, 0, device=device)   # (d, m) orthonormal store

    @torch.no_grad()
    def transform_grads(self, model):
        if self.S.shape[1] == 0:
            return
        g = flat_grads(model)
        g = g - self.S @ (self.S.t() @ g)               # project to complement
        set_flat_grads(model, g)

    @torch.no_grad()
    def _append_orthonormal(self, vecs):
        """Append columns to S, re-orthonormalising against the existing basis."""
        for v in vecs:
            if self.S.shape[1] > 0:
                v = v - self.S @ (self.S.t() @ v)        # Gram-Schmidt
            nv = v.norm()
            if float(nv) < 1e-8:
                continue
            v = (v / nv).reshape(-1, 1)
            self.S = torch.cat([self.S, v], dim=1)
            if self.max_dirs is not None and self.S.shape[1] >= self.max_dirs:
                break

    def on_task_end(self, model, loader, device="cpu"):
        vecs = []
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            vecs.append(task_grad(model, x, y))
            if len(vecs) >= self.n_dirs_per_task:
                break
        self._append_orthonormal(vecs)

    def state_bytes(self):
        return self.S.numel() * 4
