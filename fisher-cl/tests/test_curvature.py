import torch
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fisher_cl.curvature import WhitenedCurvature

torch.manual_seed(0)
torch.set_default_dtype(torch.float64)


def _fit(d=40, r=6, lam=0.1, n=24, k=4):
    """Build an operator by folding random rank-k contributions; return (F, dense)."""
    F = WhitenedCurvature(d, r, lam=lam, dtype=torch.float64)
    G = lam * torch.eye(d)
    for _ in range(n):
        B = 0.5 * torch.randn(d, k)
        F.consolidate(B, tau=1e-4)
        G = G + B @ B.T
    return F, G


def test_woodbury_inverse_matches_dense():
    F, _ = _fit()
    g = torch.randn(F.d)
    got = F.apply_inverse(g)
    want = torch.linalg.solve(F.dense(), g)     # dense reference of THIS operator
    rel = (got - want).norm() / want.norm()
    assert rel < 1e-9, rel


def test_quad_matches_dense():
    F, _ = _fit()
    v = torch.randn(F.d)
    rel = (F.quad(v) - F.dense() @ v).norm() / (F.dense() @ v).norm()
    assert rel < 1e-9, rel


def test_consolidation_low_rank_exact():
    # If total contributions fit within the rank budget, F is reconstructed exactly.
    d, r, lam = 30, 8, 0.1
    F = WhitenedCurvature(d, r, lam=lam, dtype=torch.float64)
    G = lam * torch.eye(d)
    for _ in range(3):
        B = torch.randn(d, 2)        # 6 total directions <= r=8
        F.consolidate(B, tau=1e-6)
        G = G + B @ B.T
    rel = (F.dense() - G).norm() / G.norm()
    assert rel < 1e-8, rel


def test_per_direction_gain():
    # F^{-1} u_i = u_i / (lambda + mu_i) along an eigenvector of C (Eq. 6).
    F, _ = _fit(d=25, r=5)
    mu = F.eigvals()
    Uk = F.U[:, :F.k]
    # eigvecs of C in subspace coords
    C = F.LC[:F.k, :F.k] @ F.LC[:F.k, :F.k].T
    w, V = torch.linalg.eigh(C)
    for i in range(F.k):
        u_i = Uk @ V[:, i]                       # ambient eigendirection
        out = F.apply_inverse(u_i)
        gain = (out.norm() / u_i.norm()).item()
        assert abs(gain - 1.0 / (F.lam + w[i].item())) < 1e-7


def test_ogd_limit_is_orthogonal_projection():
    # As curvature -> infinity, F^{-1} g -> (1/lambda)(I - U U^T) g (OGD).
    d, r, lam = 20, 4, 0.1
    F = WhitenedCurvature(d, r, lam=lam, dtype=torch.float64)
    big = 1e6 * torch.randn(d, r)                # enormous curvature in r directions
    F.consolidate(big, tau=1e-3)
    g = torch.randn(d)
    natural = F.apply_inverse(g)
    proj = F.project_complement(g) / lam
    rel = (natural - proj).norm() / proj.norm()
    assert rel < 1e-4, rel


def test_downdate_round_trips():
    d, r, lam = 30, 6, 1.0
    F = WhitenedCurvature(d, r, lam=lam, dtype=torch.float64)
    base = 0.4 * torch.randn(d, 4)
    F.consolidate(base, tau=1e-4)
    G_before = F.dense().clone()
    Z = 0.05 * torch.randn(d, 2)                 # small -> admissible
    F.consolidate(Z, tau=1e9)                    # fold (force in-subspace, no refresh)
    F.downdate(Z)                                # then remove it
    rel = (F.dense() - G_before).norm() / G_before.norm()
    assert rel < 1e-6, rel


def test_memory_constant_in_tasks():
    F = WhitenedCurvature(1000, 16, dtype=torch.float64)
    b0 = F.state_bytes()
    for _ in range(200):                         # 200 "tasks"
        F.consolidate(torch.randn(1000, 4), tau=1e-3)
    assert F.state_bytes() == b0                 # O(d r), independent of task count


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  ok  {name}")
    print("curvature: all passed")
