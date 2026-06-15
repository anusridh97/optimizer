"""
curvature.py -- the single whitened curvature operator F = lambda I + U C U^T.

This is the one object the paper maintains and uses three ways at once:

  (i)  preconditioner   apply_inverse(g)  = F^{-1} g            (natural gradient)
  (ii) penalty          quad(v)           = F v                 (consolidation drift)
  (iii) protected basis  U[:, :k]                               (projection subspace)

Representation (Eq. 1):  F = lambda I + U_k C U_k^T
  U  : (d, r)  with k <= r orthonormal active columns U_k = U[:, :k]
  C  : (k, k)  SPD, stored as its Cholesky factor L_C (self.LC[:k, :k])
  lambda : positive damping / isotropic floor

Inverse via Sherman-Morrison-Woodbury (Eq. 2), O(d r + r^2):
  F^{-1} g = (1/lambda) ( g - U_k (C + lambda I)^{-1} C U_k^T g )

Online consolidation (Section 4.4):
  - common case (new curvature lies in span(U_k)):  rank-k Cholesky UPDATE of
    L_C in O(r^2 k)  -- the "It Cancels" fast path.
  - enlargement case (energy outside span(U_k) exceeds tau):  rebuild the top-r
    eigenspace by a thin SVD of [U_k L_C | B] and truncate -- the intermittent
    O(d r^2) refresh.

Controlled forgetting (Section 4.6):  hyperbolic Cholesky DOWNDATE of L_C.
"""

import torch

from .cholupdate import (
    chol_update_rankk_, chol_downdate_rank1_, leverage,
)


class WhitenedCurvature:
    def __init__(self, dim, rank, lam=1e-2, device="cpu", dtype=torch.float32):
        self.d = int(dim)
        self.r = int(rank)
        self.lam = float(lam)
        self.device = device
        self.dtype = dtype
        # U: (d, r) orthonormal columns 0..k-1 active; LC: (r, r) chol of core C.
        self.U = torch.zeros(self.d, self.r, device=device, dtype=dtype)
        self.LC = torch.zeros(self.r, self.r, device=device, dtype=dtype)
        self.k = 0                       # active rank

    # ---- the three readouts -------------------------------------------------

    @torch.no_grad()
    def apply_inverse(self, g, extra_damp=0.0):
        """F^{-1} g, optionally for (F + extra_damp * I)^{-1} g.

        Adding extra_damp=gamma realises (F + gamma I)^{-1} used by the
        preconditioned step (Eq. 4): same Woodbury with lambda -> lambda+gamma.
        """
        lam = self.lam + float(extra_damp)
        if self.k == 0:
            return g / lam
        Uk = self.U[:, :self.k]
        LCk = self.LC[:self.k, :self.k]
        a = Uk.t() @ g                                  # (k,)
        C = LCk @ LCk.t()                               # (k, k) SPD
        Ca = C @ a
        Cl = C + lam * torch.eye(self.k, device=self.device, dtype=self.dtype)
        # (C + lam I)^{-1} C a  via Cholesky solve (Cl is SPD up to round-off).
        # Fall back to a jittered factor if an ill-conditioned C makes the bare
        # Cholesky fail, so an extreme step degrades gracefully instead of
        # crashing the run.
        try:
            Lcl = torch.linalg.cholesky(Cl)
        except torch.linalg.LinAlgError:
            jit = 1e-6 * float(Cl.diagonal().abs().max().clamp_min(1.0))
            Lcl = torch.linalg.cholesky(
                Cl + jit * torch.eye(self.k, device=self.device, dtype=self.dtype))
        Ma = torch.cholesky_solve(Ca.reshape(-1, 1), Lcl).reshape(-1)
        return (g - Uk @ Ma) / lam

    @torch.no_grad()
    def quad(self, v):
        """F v = lambda v + U_k C U_k^T v  (the consolidation-penalty action)."""
        if self.k == 0:
            return self.lam * v
        Uk = self.U[:, :self.k]
        LCk = self.LC[:self.k, :self.k]
        a = Uk.t() @ v
        Ca = LCk @ (LCk.t() @ a)
        return self.lam * v + Uk @ Ca

    @torch.no_grad()
    def project_complement(self, g):
        """(I - U_k U_k^T) g -- the hard-projection (OGD) limit of F^{-1}."""
        if self.k == 0:
            return g.clone()
        Uk = self.U[:, :self.k]
        return g - Uk @ (Uk.t() @ g)

    @torch.no_grad()
    def eigvals(self):
        """Curvature eigenvalues mu_i (of C); gain along u_i is 1/(lambda+mu_i)."""
        if self.k == 0:
            return torch.zeros(0, device=self.device, dtype=self.dtype)
        s = torch.linalg.svdvals(self.LC[:self.k, :self.k])
        return s * s

    # ---- online consolidation ----------------------------------------------

    @torch.no_grad()
    def consolidate(self, B, tau=1e-3):
        """Fold a rank-k curvature contribution B B^T into F.  B is (d, k).

        Fast path (B essentially in span(U_k)): O(r^2 k) rank-k Cholesky update.
        Refresh path (residual energy > tau): O(d r^2) SVD rebuild + truncation.
        """
        if B.dim() == 1:
            B = B.reshape(-1, 1)
        # Drop any non-finite columns so a single divergent batch can never
        # corrupt the maintained factor (which would break every later solve).
        finite = torch.isfinite(B).all(dim=0)
        if not bool(finite.all()):
            B = B[:, finite]
        if B.shape[1] == 0:
            return "skip"
        if self.k == 0:
            self._refresh_with(B)
            return "refresh"
        Uk = self.U[:, :self.k]
        A = Uk.t() @ B                       # (k, kB) in-subspace coordinates
        R = B - Uk @ A                       # (d, kB) residual
        if float(R.norm()) > tau:
            self._refresh_with(B)            # enlarge + eigen-truncate
            return "refresh"
        chol_update_rankk_(self.LC[:self.k, :self.k], A)   # It Cancels fast path
        return "update"

    @torch.no_grad()
    def _refresh_with(self, B):
        """Rebuild the top-r eigenspace of (current curvature + B B^T).

        Current curvature U_k C U_k^T has square-root factor U_k L_C (d x k).
        Stacking with B gives M with M M^T = U_k C U_k^T + B B^T; a thin SVD of
        M yields the orthonormal directions and (singular value)^2 eigenvalues.
        """
        if self.k > 0:
            root = self.U[:, :self.k] @ self.LC[:self.k, :self.k]   # (d, k)
            M = torch.cat([root, B], dim=1)
        else:
            M = B
        Q, S, _ = torch.linalg.svd(M, full_matrices=False)          # Q:(d, m)
        keep = min(self.r, S.shape[0])
        self.U.zero_()
        self.LC.zero_()
        self.U[:, :keep] = Q[:, :keep]
        # C = diag(S^2)  ->  chol(C) = diag(S)
        self.LC[:keep, :keep] = torch.diag(S[:keep])
        self.k = keep

    # ---- controlled forgetting ---------------------------------------------

    @torch.no_grad()
    def downdate(self, Z, tol=1e-6):
        """Remove a task's accumulated contribution Z Z^T from F.  Z is (d, m).

        Projects Z onto the current subspace and hyperbolically downdates L_C
        per column, skipping any column whose leverage ||L_C^{-1} a|| >= 1
        (inadmissible -- would break positive-definiteness, Section 4.6).
        """
        if self.k == 0:
            return {"removed": 0, "skipped": 0}
        if Z.dim() == 1:
            Z = Z.reshape(-1, 1)
        A = self.U[:, :self.k].t() @ Z       # (k, m) in-subspace coordinates
        removed = skipped = 0
        for j in range(A.shape[1]):
            col = A[:, j]
            if float(leverage(self.LC[:self.k, :self.k], col)) < 1.0 - tol:
                chol_downdate_rank1_(self.LC[:self.k, :self.k], col, check=False)
                removed += 1
            else:
                skipped += 1
        return {"removed": removed, "skipped": skipped}

    # ---- diagnostics --------------------------------------------------------

    @torch.no_grad()
    def dense(self):
        """Materialise F as a dense (d, d) matrix (for tests/small d only)."""
        F = self.lam * torch.eye(self.d, device=self.device, dtype=self.dtype)
        if self.k > 0:
            Uk = self.U[:, :self.k]
            C = self.LC[:self.k, :self.k] @ self.LC[:self.k, :self.k].t()
            F = F + Uk @ C @ Uk.t()
        return F

    def state_bytes(self):
        """O(d r) memory footprint -- constant in the number of tasks."""
        el = torch.finfo(self.dtype).bits // 8
        return (self.U.numel() + self.LC.numel()) * el
