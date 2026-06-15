"""
cholupdate.py -- O(r^2) Cholesky rank-1 / rank-k UPDATE and DOWNDATE.

This is the numerical primitive the paper relies on to keep the whitened
curvature operator current online in O(r^2) per contribution instead of the
O(r^3) it would cost to re-factor from scratch ("It Cancels", anon2026cancels).

It is vendored, in spirit, from the streaming-memory fast path used elsewhere in
the lab's stack:

  echo-ska-440m/koopman_lm/cholesky_update.py :: cholesky_rank1_update_ / update_L_only
  echo-ska-440m/koopman_lm/factor_scan.py     :: rank1_chol_update_ / rankk_chol_update_

Those operate on the SKA operator's Gram factor; here we only need the single-
matrix (non-batched) variants that maintain the Cholesky factor L_C of the r x r
curvature core C = L_C L_C^T.  The DOWNDATE (needed for controlled forgetting,
Section 4.6 of the paper) is added on top -- the SKA stack only ever updates.

All routines run under no_grad and modify L in place.  L is a numerics-only
carrier; it is never differentiated.
"""

import torch


@torch.no_grad()
def chol_update_rank1_(L: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """In-place rank-1 Cholesky UPDATE: L L^T <- L L^T + x x^T.

    Givens-rotation sweep over the r columns (the same rotation used by the
    vendored cholesky_rank1_update_).  L is lower-triangular and modified in
    place; x is consumed via an internal copy.  O(r^2).
    """
    x = x.clone()
    n = L.shape[0]
    for k in range(n):
        a = L[k, k]
        b = x[k]
        rho = torch.hypot(a, b)
        # guard a degenerate column (a == b == 0)
        rho = torch.where(rho == 0, torch.ones_like(rho), rho)
        c = a / rho
        s = b / rho
        Lk = L[k:, k].clone()
        xk = x[k:].clone()
        L[k:, k] = c * Lk + s * xk
        x[k:] = c * xk - s * Lk
    return L


@torch.no_grad()
def chol_update_rankk_(L: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
    """In-place rank-k Cholesky update: L L^T <- L L^T + X X^T, X is (r, k).

    k sequential rank-1 sweeps -> O(r^2 k) flops, matching the paper's claimed
    cost for folding a rank-k Fisher contribution into the whitened core.
    """
    for j in range(X.shape[1]):
        chol_update_rank1_(L, X[:, j])
    return L


@torch.no_grad()
def leverage(L: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """||L^{-1} x||_2, the leverage that controls downdate admissibility.

    A rank-1 downdate L L^T - x x^T stays SPD iff this is < 1 (Section 4.6).
    """
    p = torch.linalg.solve_triangular(L, x.reshape(-1, 1), upper=False)
    return p.norm()


@torch.no_grad()
def chol_downdate_rank1_(L: torch.Tensor, x: torch.Tensor,
                         check: bool = True) -> torch.Tensor:
    """In-place rank-1 Cholesky DOWNDATE: L L^T <- L L^T - x x^T.

    LINPACK-style hyperbolic sweep.  Admissible iff ||L^{-1} x||_2 < 1, i.e. the
    downdated matrix remains SPD; otherwise raises (when check=True).  O(r^2).
    """
    if check:
        lev = leverage(L, x)
        if not bool(lev < 1.0):
            raise ValueError(
                f"downdate inadmissible: leverage ||L^-1 x|| = {float(lev):.4f} >= 1"
            )
    x = x.clone()
    n = L.shape[0]
    for k in range(n):
        Lkk = L[k, k]
        t = Lkk * Lkk - x[k] * x[k]
        if bool(t <= 0):
            raise ValueError("downdate inadmissible: non-positive pivot")
        r = torch.sqrt(t)
        c = r / Lkk
        s = x[k] / Lkk
        L[k, k] = r
        if k + 1 < n:
            Lcol = L[k + 1:, k].clone()
            L[k + 1:, k] = (Lcol - s * x[k + 1:]) / c
            x[k + 1:] = c * x[k + 1:] - s * L[k + 1:, k]
    return L


@torch.no_grad()
def chol_downdate_rankk_(L: torch.Tensor, X: torch.Tensor,
                         check: bool = True) -> torch.Tensor:
    """In-place rank-k downdate: L L^T <- L L^T - X X^T, X is (r, k)."""
    for j in range(X.shape[1]):
        chol_downdate_rank1_(L, X[:, j], check=check)
    return L
