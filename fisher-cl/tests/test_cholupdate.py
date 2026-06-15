import torch
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fisher_cl.cholupdate import (
    chol_update_rank1_, chol_update_rankk_, chol_downdate_rank1_,
    chol_downdate_rankk_, leverage,
)

torch.manual_seed(0)
torch.set_default_dtype(torch.float64)


def _spd(r):
    A = torch.randn(r, r)
    return A @ A.T + r * torch.eye(r)


def test_rank1_update_matches_fresh_cholesky():
    r = 12
    G = _spd(r)
    L = torch.linalg.cholesky(G)
    x = 0.3 * torch.randn(r)
    chol_update_rank1_(L, x)
    err = (L @ L.T - (G + torch.outer(x, x))).abs().max().item()
    assert err < 1e-10, err


def test_rankk_update_matches_fresh_cholesky():
    r, k = 16, 5
    G = _spd(r)
    L = torch.linalg.cholesky(G)
    X = 0.3 * torch.randn(r, k)
    chol_update_rankk_(L, X)
    err = (L @ L.T - (G + X @ X.T)).abs().max().item()
    assert err < 1e-10, err


def test_downdate_inverts_update():
    r = 14
    G = _spd(r)
    L = torch.linalg.cholesky(G).clone()
    x = 0.2 * torch.randn(r)
    chol_update_rank1_(L, x)          # L L^T = G + xx^T
    chol_downdate_rank1_(L, x)        # back to G
    err = (L @ L.T - G).abs().max().item()
    assert err < 1e-9, err


def test_downdate_matches_target():
    r = 10
    G = _spd(r) + 5.0 * torch.eye(r)   # well-conditioned so downdate is admissible
    L = torch.linalg.cholesky(G).clone()
    x = 0.1 * torch.randn(r)
    assert float(leverage(L, x)) < 1.0
    chol_downdate_rank1_(L, x)
    err = (L @ L.T - (G - torch.outer(x, x))).abs().max().item()
    assert err < 1e-9, err


def test_downdate_inadmissible_raises():
    r = 6
    G = _spd(r)
    L = torch.linalg.cholesky(G).clone()
    x = 100.0 * torch.randn(r)         # huge -> leverage >= 1
    raised = False
    try:
        chol_downdate_rank1_(L, x)
    except ValueError:
        raised = True
    assert raised


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  ok  {name}")
    print("cholupdate: all passed")
