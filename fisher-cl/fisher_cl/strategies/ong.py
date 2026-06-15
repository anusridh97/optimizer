"""
ong.py -- Orthogonal Natural Gradient (ong2025orthogonal / Yadav et al.).

Couples a natural-gradient preconditioner with an orthogonal projection onto the
complement of stored old-task gradients.  This implementation keeps:

  * a diagonal Fisher preconditioner  D = diag(F_hat)  (the "natural" part), and
  * an OGD-style orthonormal store S of old-task gradients  (the "orthogonal"
    part),

and applies them in the order the paper flags as geometry-sensitive
(ong2025orthogonal report that naively preconditioning a Euclidean projection
can WORSEN forgetting because projection and descent live in different
geometries).  `whiten_then_project=True` projects in the whitened space (the
geometrically consistent order); the default reproduces the mismatched order so
the failure mode is reproducible against the shared operator.

This is a faithful-in-spirit baseline, not a line-for-line port; it is the
"natural-gradient-projection" comparator the paper lists.
"""

import torch

from .base import Strategy
from ..utils import flat_grads, set_flat_grads, num_params, task_grad
from .ewc import _diag_fisher


class ONG(Strategy):
    name = "ong"

    def __init__(self, model, n_dirs_per_task=50, fisher="true",
                 fisher_batches=4, damp=1e-2, whiten_then_project=False,
                 device="cpu"):
        self.d = num_params(model)
        self.n_dirs_per_task = int(n_dirs_per_task)
        self.fisher = fisher
        self.fisher_batches = int(fisher_batches)
        self.damp = float(damp)
        self.whiten_then_project = bool(whiten_then_project)
        self.device = device
        self.S = torch.zeros(self.d, 0, device=device)
        self.diag = torch.zeros(self.d, device=device)   # accumulated diagonal Fisher (starts at 0)

    @torch.no_grad()
    def transform_grads(self, model):
        g = flat_grads(model)
        # Normalized diagonal natural gradient: gain = damp / (F_hat + damp) per
        # coordinate -- ~1 where no Fisher has accumulated (plastic; recovers the
        # base SGD step at lr=eta) and -> 0 where F_hat is large (suppressed).
        # This keeps the effective learning rate sane (an un-normalized
        # 1/(F_hat+damp) blows up by 1/damp in plastic directions).
        Dinv = self.damp / (self.diag + self.damp)
        if self.whiten_then_project and self.S.shape[1] > 0:
            # consistent geometry: project the preconditioned gradient
            ng = Dinv * g
            ng = ng - self.S @ (self.S.t() @ ng)
            set_flat_grads(model, ng)
        else:
            # Euclidean projection THEN precondition (the mismatched order)
            if self.S.shape[1] > 0:
                g = g - self.S @ (self.S.t() @ g)
            set_flat_grads(model, Dinv * g)

    @torch.no_grad()
    def _append_orthonormal(self, vecs):
        for v in vecs:
            if self.S.shape[1] > 0:
                v = v - self.S @ (self.S.t() @ v)
            nv = v.norm()
            if float(nv) < 1e-8:
                continue
            self.S = torch.cat([self.S, (v / nv).reshape(-1, 1)], dim=1)

    def on_task_end(self, model, loader, device="cpu"):
        fish = _diag_fisher(model, loader, device, self.fisher_batches, self.fisher)
        self.diag = self.diag + fish
        vecs = []
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            vecs.append(task_grad(model, x, y))
            if len(vecs) >= self.n_dirs_per_task:
                break
        self._append_orthonormal(vecs)

    def state_bytes(self):
        return (self.S.numel() + self.diag.numel()) * 4
