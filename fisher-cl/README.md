# fisher-cl

A small, runnable research package for the method in **"Optimizing for Continual
Learning and Forgetting."** It maintains **one** bounded-rank whitened Fisher
operator

```
F = λI + U C Uᵀ        U ∈ ℝ^{d×r} orthonormal,  C ∈ ℝ^{r×r} SPD (stored as its Cholesky factor L_C)
```

and uses it three ways at once — as the **preconditioner**, the **consolidation
penalty**, and the **protected subspace** — in a single consistent geometry. The
operator is kept current online by the **O(r²) Cholesky update** ("It Cancels"),
so memory is **O(dr), constant in the number of tasks**, unlike the task-growing
gradient stores of projection methods. Elastic Weight Consolidation and
Orthogonal Gradient Descent fall out as the penalty-only and hard-projection
limits, and a stable hyperbolic **downdate** gives controlled forgetting.

The package ships the proposed method, the baselines it is compared against, data
streams, an experiment harness, and tests — everything runs on CPU.

## Install

```bash
pip install -e .                 # torch only; CPU is fine
pip install -e ".[vision]"       # adds torchvision for Permuted-MNIST / Split-CIFAR-100
```

## Quickstart

```bash
# Offline comparison (synthetic stream, no download), all methods:
python experiments/run.py --benchmark synthetic --n_tasks 5

# Harder synthetic regime (smaller cluster separation -> real forgetting):
python experiments/run.py --benchmark synthetic --n_tasks 5 --sep 0.25

# Permuted-MNIST, proposed method vs the two limits, at matched memory:
python experiments/run.py --benchmark permuted_mnist --n_tasks 10 \
    --methods shared_operator ewc ogd --rank 32 --ogd_dirs 32
```

```python
from fisher_cl import data, models, build_strategy, run_stream, summarize

tasks = data.synthetic(n_tasks=5)
model = models.MLP()
strat = build_strategy("shared_operator", model, rank=32, lam=1e-2, beta=1.0)
R = run_stream(model, tasks, strat, lr=0.1, epochs=1)   # accuracy matrix R[i][j]
print(summarize(R))   # {'avg_acc', 'forgetting', 'bwt'}
```

## The O(r²) update

`fisher_cl/cholupdate.py` is the numerical primitive the method depends on:
rank-1 / rank-k Cholesky **update** and **downdate** of the curvature core's
factor `L_C`, in O(r²) per contribution instead of the O(r³) of a from-scratch
re-factorization. It is vendored, in spirit, from the lab's streaming-memory fast
path (`koopman_lm/cholesky_update.py`, `koopman_lm/factor_scan.py`), reduced to
the single-matrix variants needed here; the downdate (for controlled forgetting)
is added on top, since that stack only ever updates.

`fisher_cl/curvature.py` (`WhitenedCurvature`) wraps this into the operator F and
exposes its three roles: `apply_inverse` (Woodbury `(F+γI)⁻¹g`), `quad`
(`F v`, the penalty action), `project_complement` (the OGD limit), `consolidate`
(fold `BBᵀ` via the fast update, with an O(dr²) SVD refresh only when a
contribution's residual energy leaves `span(U)`), and `downdate`.

## Methods

| key in `build_strategy` | what it is | role here |
|---|---|---|
| `shared_operator` | the proposed single-operator method (Algorithm 1) | **the method** |
| `ewc`, `online_ewc` | Elastic Weight Consolidation (diagonal Fisher penalty) | **penalty-only limit** |
| `ogd` | Orthogonal Gradient Descent (growing orthonormal store) | **hard-projection limit** |
| `ong` | Orthogonal Natural Gradient (diagonal whiten + projection) | natural-gradient-projection comparator |
| `finetune` | plain SGD, no protection | lower bound |
| `kfac_laplace`, `fopng` | K-FAC online Laplace; Fisher-orthogonal projected NG | **documented stubs** (`NotImplementedError`) |

`shared_operator`, `ewc`/`online_ewc`, `ogd`, `ong`, and `finetune` are fully
implemented. `kfac_laplace` and `fopng` are honest stubs that raise
`NotImplementedError` with a note on what they would require — they are listed for
completeness but not yet built.

All strategies operate on the flat parameter vector and use the **same** base
optimizer (`SGD(lr=η)`); the only thing that differs between methods is what they
do in `penalty` / `transform_grads` / `on_task_end`.

### A note on the step normalization

The paper's update is `Δθ = -η(F+γI)⁻¹[g + βF(θ-θ*)]`. The natural-gradient gain
`1/(λ+μ_i)` carries an overall `1/λ` that, in plastic (uncurved) directions, would
make the effective learning rate `η/λ` — huge for small λ. By default
(`normalize=True`) `shared_operator` rescales the **data** step by λ, so the gain
is `λ/(λ+μ_i)` — ~1 where nothing is consolidated (so `η` keeps its usual meaning
and the first task is plain SGD) and → 0 in heavily consolidated directions (the
OGD limit). This only rescales by the constant λ, so the EWC and OGD limits — which
depend on `μ_i/λ`, not the absolute scale — are unchanged. The **penalty** acts
through the consolidated curvature `UCUᵀ` only (not the damping `λI`), so there is
no anchor pull until a task has actually been consolidated, exactly like EWC's
first task. Pass `normalize=False` to recover the paper's formula verbatim.

## Data streams (`fisher_cl/data.py`)

- `synthetic` — permuted class-conditional Gaussian clusters; a download-free
  Permuted-MNIST analogue that is genuinely learnable *and* generalizes, so the
  whole pipeline (and the tests) run offline. `--sep` controls difficulty.
- `permuted_mnist`, `split_cifar100` — the real benchmarks (need torchvision +
  a one-time download).

## Metrics (`fisher_cl/metrics.py`)

Average accuracy, average forgetting, and backward transfer, computed from the
accuracy matrix `R[i][j]` (accuracy on task `j` after training through task `i`).

## Tests

```bash
python tests/test_cholupdate.py   # update/downdate vs fresh Cholesky; downdate inverts update
python tests/test_curvature.py    # Woodbury inverse, quad, low-rank consolidation, OGD limit, downdate, constant memory
python tests/test_smoke.py        # full pipeline on synthetic data, all strategies
```

The math tests check the operator against dense references (Woodbury inverse to
< 1e-9, the per-direction gain `1/(λ+μ_i)`, the OGD orthogonal-projection limit,
downdate round-trip, and memory that stays constant as tasks accumulate). The
smoke test runs the end-to-end engine for every strategy and checks that each
learns the current task, that the operator's state is bounded, and that it forgets
no more than naive finetuning.

## Layout → paper

```
fisher_cl/
  cholupdate.py     §4.4  O(r²) Cholesky update/downdate ("It Cancels")
  curvature.py      §3.2  the single operator F = λI + UCUᵀ and its three roles
  strategies/
    shared_operator.py  §3.3  the unified update (Algorithm 1)
    ewc.py              §3.3  EWC / online EWC — penalty-only limit
    ogd.py              §3.3  OGD — hard-projection limit
    ong.py              §1    ONG — natural-gradient-projection comparator
    extra.py            finetune lower bound; K-FAC Laplace & FOPNG stubs
  utils.py          curvature roots B (true / empirical Fisher), flat param/grad views
  models.py         MLP, SmallCNN
  data.py           §5    synthetic / Permuted-MNIST / Split-CIFAR-100 streams
  metrics.py        §5    average accuracy, forgetting, backward transfer
  engine.py         the train/eval loop that wires the strategy hooks
experiments/run.py  compare methods on a stream, print a summary table
tests/              the three suites above
```
