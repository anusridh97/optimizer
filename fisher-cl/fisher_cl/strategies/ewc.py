"""
ewc.py -- Elastic Weight Consolidation (kirkpatrick2017) and Online EWC
(huszar2018 / schwarz2018).

These are the penalty-only limit of the shared operator: a quadratic drift
penalty (beta/2)(theta - theta*)^T diag(F) (theta - theta*) with a DIAGONAL
Fisher, optimised by an ordinary optimiser (the penalty geometry and the update
geometry disagree -- exactly the mismatch the paper removes).

EWC keeps one (anchor, diagonal-Fisher) pair per task; Online EWC keeps a single
running pair (Fisher decayed by `gamma_online` and accumulated).
"""

import torch
import torch.nn.functional as TF

from .base import Strategy
from ..utils import flat_params, num_params


def _diag_fisher(model, loader, device, n_batches, mode="true"):
    """Diagonal empirical/true Fisher: mean over examples of (grad logp)^2."""
    d = num_params(model)
    fisher = torch.zeros(d, device=device)
    count = 0
    bi = 0
    for x, y in loader:
        x = x.to(device)
        for i in range(x.shape[0]):
            model.zero_grad(set_to_none=True)
            logits = model(x[i:i + 1])
            with torch.no_grad():
                probs = torch.softmax(logits.float(), -1)
                if mode == "true":
                    probs = torch.nan_to_num(probs, nan=0.0, posinf=0.0,
                                             neginf=0.0).clamp_min(0.0)
                    if not torch.isfinite(probs).all() or probs.sum() <= 0:
                        probs = torch.ones_like(probs) / probs.shape[-1]
                    yi = torch.multinomial(probs, 1).reshape(-1)
                else:
                    yi = probs.argmax(-1)
            loss = TF.cross_entropy(logits, yi)
            g = torch.autograd.grad(loss, list(model.parameters()))
            flat = torch.cat([gi.reshape(-1) for gi in g])
            fisher += flat * flat
            count += 1
        bi += 1
        if bi >= n_batches:
            break
    model.zero_grad(set_to_none=True)
    return fisher / max(count, 1)


class EWC(Strategy):
    name = "ewc"

    def __init__(self, model, beta=1e3, fisher="true", fisher_batches=4,
                 online=False, gamma_online=0.9, device="cpu"):
        self.beta = float(beta)
        self.fisher = fisher
        self.fisher_batches = int(fisher_batches)
        self.online = bool(online)
        self.gamma_online = float(gamma_online)
        self.device = device
        # list of (anchor, diag_fisher); online mode keeps a single entry
        self.tasks = []
        self._running_fisher = None

    def penalty(self, model):
        theta = flat_params(model)
        pen = torch.zeros((), device=theta.device)
        for anchor, fish in self.tasks:
            pen = pen + (fish * (theta - anchor) ** 2).sum()
        return 0.5 * self.beta * pen

    def on_task_end(self, model, loader, device="cpu"):
        fish = _diag_fisher(model, loader, device, self.fisher_batches, self.fisher)
        anchor = flat_params(model).clone()
        if self.online:
            if self._running_fisher is None:
                self._running_fisher = fish
            else:
                self._running_fisher = self.gamma_online * self._running_fisher + fish
            self.tasks = [(anchor, self._running_fisher)]
        else:
            self.tasks.append((anchor, fish))

    def state_bytes(self):
        el = 4
        return sum(a.numel() + f.numel() for a, f in self.tasks) * el


class OnlineEWC(EWC):
    name = "online_ewc"

    def __init__(self, model, beta=1e3, fisher="true", fisher_batches=4,
                 gamma_online=0.9, device="cpu"):
        super().__init__(model, beta=beta, fisher=fisher,
                         fisher_batches=fisher_batches, online=True,
                         gamma_online=gamma_online, device=device)
