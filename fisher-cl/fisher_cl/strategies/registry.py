"""registry.py -- map a method name to its Strategy builder."""

from .shared_operator import SharedOperator
from .ewc import EWC, OnlineEWC
from .ogd import OGD
from .ong import ONG
from .extra import Finetune, KroneckerLaplace, FOPNG

REGISTRY = {
    "shared_operator": SharedOperator,   # the proposed method
    "ewc": EWC,
    "online_ewc": OnlineEWC,
    "ogd": OGD,
    "ong": ONG,
    "finetune": Finetune,
    "kfac_laplace": KroneckerLaplace,    # stub
    "fopng": FOPNG,                      # stub
}


def build_strategy(name, model, device="cpu", **kwargs):
    if name not in REGISTRY:
        raise KeyError(f"unknown strategy '{name}'. choices: {sorted(REGISTRY)}")
    return REGISTRY[name](model, device=device, **kwargs)
