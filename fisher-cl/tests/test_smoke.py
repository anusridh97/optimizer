import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
from fisher_cl import data, models, build_strategy, run_stream, summarize


def _run(method, **kw):
    torch.manual_seed(0)
    tasks = data.synthetic(n_tasks=4, n_train=600, n_test=200, seed=0)
    model = models.MLP(in_dim=784, n_classes=10)
    strat = build_strategy(method, model, **kw)
    R = run_stream(model, tasks, strat, lr=0.1, epochs=1, log=False)
    return R, strat


def test_finetune_runs():
    R, s = _run("finetune")
    assert summarize(R)["avg_acc"] >= 0.0


def test_shared_operator_learns_and_is_bounded():
    R, s = _run("shared_operator", rank=16, lam=1e-2, beta=1.0)
    out = summarize(R)
    # learns the current task at least
    assert R[0][0] > 0.3
    # bounded memory: rank-16 operator over d params, independent of #tasks
    assert s.state_bytes() == s.F.state_bytes()
    print("  shared_operator:", out, "state", s.state_bytes(), "bytes")


def test_ewc_runs():
    R, s = _run("ewc", beta=1e3)
    assert R[0][0] > 0.3


def test_ogd_grows_store():
    R, s = _run("ogd", n_dirs_per_task=10)
    assert s.S.shape[1] > 0           # store grows with tasks
    print("  ogd store dirs:", s.S.shape[1])


def test_ong_runs():
    R, s = _run("ong", n_dirs_per_task=10)
    assert R[0][0] > 0.3


def test_shared_operator_beats_finetune_on_forgetting():
    Rf, _ = _run("finetune")
    Rs, _ = _run("shared_operator", rank=16, beta=2.0, lam=1e-2)
    # the operator should forget no more than naive finetuning (usually much less)
    assert summarize(Rs)["forgetting"] <= summarize(Rf)["forgetting"] + 0.05


if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"  ok  {name}")
    print("smoke: all passed")
