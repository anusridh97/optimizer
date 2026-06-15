"""
shared_operator.py -- the proposed method (Algorithm 1).

One whitened curvature operator F = lambda I + U C U^T is maintained and used
three ways at once.  Per step (Eq. 4):

    p     = (F + gamma I)^{-1} [ g + beta * F (theta - theta*) ]
    theta = theta - eta * p

so the data gradient is preconditioned by F^{-1}, the consolidation penalty is
defined by the SAME F, and -- because preconditioner, penalty, and protected
subspace are one metric -- there is no Euclidean-vs-Fisher mismatch.

At each task boundary the task's curvature is folded into F online via the
O(r^2 k) whitened update (with intermittent O(d r^2) chart refresh), and the
anchor theta* is reset.  Memory is O(d r), constant in the number of tasks.

The base optimiser is plain SGD with lr = eta: all preconditioning happens in
transform_grads, so optimizer.step() just applies theta -= eta * p.
"""

import torch

from .base import Strategy
from ..curvature import WhitenedCurvature
from ..utils import (
    num_params, flat_params, flat_grads, set_flat_grads, fisher_roots,
)


class SharedOperator(Strategy):
    name = "shared_operator"

    def __init__(self, model, rank=32, lam=1e-2, beta=1.0, gamma=0.0,
                 tau=1e-3, fisher="true", fisher_batches=8, fisher_chunk=8,
                 normalize=True, device="cpu", dtype=torch.float32):
        d = num_params(model)
        self.F = WhitenedCurvature(d, rank, lam=lam, device=device, dtype=dtype)
        self.lam = float(lam)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.normalize = bool(normalize)
        self.tau = float(tau)
        self.fisher = fisher
        self.fisher_batches = int(fisher_batches)
        self.fisher_chunk = int(fisher_chunk)
        self.device = device
        self.dtype = dtype
        # anchor theta* := consolidated params carried into the current task
        self.anchor = flat_params(model).to(dtype)

    @torch.no_grad()
    def transform_grads(self, model):
        theta = flat_params(model).to(self.dtype)
        g = flat_grads(model).to(self.dtype)
        if self.normalize:
            # Data step: the natural gradient (F+gamma I)^{-1} g carries an
            # overall 1/lambda scale in flat directions (its per-direction gain
            # is 1/(lambda+mu_i), Eq. 6).  We multiply by lambda so the gain is
            # lambda/(lambda+mu_i) -- ~1 in plastic directions (mu_i=0), so the
            # base learning rate eta keeps its usual meaning, and -> 0 in heavily
            # consolidated directions (the OGD hard-projection limit).  This only
            # rescales by the constant lambda, so the EWC penalty-only and OGD
            # limits, which depend on mu_i/lambda, are unchanged.
            data = self.lam * self.F.apply_inverse(g, extra_damp=self.gamma)
            # Consolidation penalty through the CONSOLIDATED curvature U C U^T
            # only -- NOT the isotropic damping lambda I.  So there is no penalty
            # until a task has actually been consolidated (matching EWC's
            # first-task behaviour: pure SGD on task 0) and the anchor spring
            # only ever pulls in directions important to past tasks.  Including
            # the lambda I part would add a full-strength beta L2-to-anchor on
            # every parameter, over-regularizing and starving plasticity.
            drift = theta - self.anchor
            lowrank = self.F.quad(drift) - self.lam * drift          # U C U^T drift
            pen = self.F.apply_inverse(self.beta * lowrank, extra_damp=self.gamma)
            p = data + pen
        else:
            # Exact Eq. 4 as written: (F+gamma I)^{-1} [ g + beta F (theta-theta*) ].
            # Faithful to the paper, but eta must absorb the 1/lambda scale.
            pen = self.beta * self.F.quad(theta - self.anchor)
            p = self.F.apply_inverse(g + pen, extra_damp=self.gamma)
        set_flat_grads(model, p.to(flat_params(model).dtype))

    def on_task_end(self, model, loader, device="cpu"):
        # fold this task's curvature into F (online, in chunks)
        seen = 0
        for x, _ in loader:
            x = x.to(device)
            B = fisher_roots(model, x, mode=self.fisher,
                             max_examples=self.fisher_chunk).to(self.dtype)
            self.F.consolidate(B, tau=self.tau)
            seen += 1
            if seen >= self.fisher_batches:
                break
        # reset the anchor to the (now consolidated) parameters
        self.anchor = flat_params(model).to(self.dtype)

    def state_bytes(self):
        return self.F.state_bytes()
