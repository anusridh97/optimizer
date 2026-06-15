"""
fisher_cl -- one bounded-rank whitened Fisher operator for continual learning
and forgetting, plus the baselines it is tested against.

The single operator (curvature.WhitenedCurvature) serves as preconditioner,
consolidation penalty, and protected subspace at once; it is kept current online
by the O(r^2) Cholesky update vendored in cholupdate.py ("It Cancels").
"""

from .curvature import WhitenedCurvature
from .strategies.registry import REGISTRY, build_strategy
from .engine import run_stream, evaluate
from .metrics import summarize, average_accuracy, forgetting, backward_transfer
from . import data, models

__all__ = [
    "WhitenedCurvature", "REGISTRY", "build_strategy",
    "run_stream", "evaluate", "summarize",
    "average_accuracy", "forgetting", "backward_transfer",
    "data", "models",
]
