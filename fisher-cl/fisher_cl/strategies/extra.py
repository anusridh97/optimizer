"""
extra.py -- a plain fine-tuning lower bound, plus documented stubs for the two
heavier comparators the paper lists.

Finetune        : no continual-learning mechanism at all -- the catastrophic
                  forgetting lower bound every method should beat.

KroneckerLaplace : online structured (K-FAC) Laplace (ritter2018).  This needs
                  per-layer Kronecker factors A (input cov) and G (pre-activation
                  grad cov) accumulated online; the penalty is
                  (beta/2) sum_l vec(dW_l)^T (A_l (x) G_l) vec(dW_l).  Implementing
                  it faithfully means hooking every Linear/Conv layer, so it is
                  left as a typed stub with the exact interface the engine
                  expects.  It is the Kronecker point in the same penalty family
                  the shared operator generalises (Section 3, "EWC as the
                  penalty-only limit").

FOPNG            : Fisher-orthogonal projected natural gradient (garg2026fopng):
                  project onto the Fisher-orthogonal complement of stored
                  old-task gradients, then take a natural-gradient step.  Stubbed
                  for the same reason (needs the per-layer Fisher factors ONG/KFAC
                  build).  The shared operator subsumes the intent: its single
                  metric makes preconditioner and projection share one geometry.

Filling these in only requires implementing on_task_end (build the factors) and
transform_grads / penalty (apply them); everything else in the harness is ready.
"""

from .base import Strategy


class Finetune(Strategy):
    """No regularisation, no projection -- the forgetting lower bound."""
    name = "finetune"

    def __init__(self, model=None, **kw):
        pass


class KroneckerLaplace(Strategy):
    name = "kfac_laplace"

    def __init__(self, model=None, **kw):
        raise NotImplementedError(
            "KroneckerLaplace (ritter2018) stub: implement per-layer K-FAC "
            "factors in on_task_end and the Kronecker penalty in penalty(). "
            "See extra.py docstring for the required interface."
        )


class FOPNG(Strategy):
    name = "fopng"

    def __init__(self, model=None, **kw):
        raise NotImplementedError(
            "FOPNG (garg2026fopng) stub: implement the Fisher-orthogonal "
            "projected natural-gradient step in transform_grads using per-layer "
            "Fisher factors built in on_task_end."
        )
