"""
base.py -- the strategy interface shared by every method.

A Strategy plugs into the training loop at three points:

  penalty(model)         -> scalar tensor added to the task loss BEFORE backward
                            (autograd-based regularisers, e.g. EWC).
  transform_grads(model) -> rewrite .grad AFTER backward
                            (gradient surgery / preconditioning, e.g. OGD, ours).
  on_task_end(model, loader)
                         -> update curvature / anchors / stores at a task boundary.

state_bytes() reports the method's persistent memory so the bounded-rank
operator can be compared against task-growing gradient stores.
"""

import torch


class Strategy:
    name = "base"

    def penalty(self, model):
        return torch.zeros((), device=next(model.parameters()).device)

    def transform_grads(self, model):
        pass

    def on_task_end(self, model, loader, device="cpu"):
        pass

    def state_bytes(self):
        return 0
