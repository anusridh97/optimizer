"""
run.py -- compare continual-learning methods on a task stream.

Examples
--------
# offline smoke test (no download), all methods:
python experiments/run.py --benchmark synthetic --n_tasks 5

# Permuted-MNIST, just the proposed method vs EWC and OGD:
python experiments/run.py --benchmark permuted_mnist --n_tasks 10 \
    --methods shared_operator ewc ogd --epochs 1

# matched-memory study: cap OGD's store and set the operator rank
python experiments/run.py --benchmark permuted_mnist --methods shared_operator ogd \
    --rank 32 --ogd_dirs 32
"""

import argparse
import json
import sys
import os

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from fisher_cl import data, models, build_strategy, run_stream, summarize


def make_model(benchmark, n_classes, device):
    if benchmark == "split_cifar100":
        return models.SmallCNN(n_classes=n_classes).to(device)
    dim = 784 if benchmark in ("permuted_mnist",) else 784
    return models.MLP(in_dim=dim, n_classes=n_classes).to(device)


def method_kwargs(name, args):
    if name == "shared_operator":
        return dict(rank=args.rank, lam=args.lam, beta=args.beta,
                    gamma=args.gamma, fisher=args.fisher)
    if name in ("ewc", "online_ewc"):
        return dict(beta=args.ewc_beta, fisher=args.fisher)
    if name == "ogd":
        return dict(n_dirs_per_task=args.ogd_dirs)
    if name == "ong":
        return dict(n_dirs_per_task=args.ogd_dirs, fisher=args.fisher,
                    whiten_then_project=args.ong_whiten)
    return {}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--benchmark", default="synthetic",
                   choices=["synthetic", "permuted_mnist", "split_cifar100"])
    p.add_argument("--methods", nargs="+",
                   default=["finetune", "ewc", "ogd", "ong", "shared_operator"])
    p.add_argument("--n_tasks", type=int, default=5)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    # shared-operator hyperparameters
    p.add_argument("--rank", type=int, default=32)
    p.add_argument("--lam", type=float, default=1e-2)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--gamma", type=float, default=0.0)
    p.add_argument("--fisher", default="true", choices=["true", "empirical"])
    # baseline hyperparameters
    p.add_argument("--ewc_beta", type=float, default=1e3)
    p.add_argument("--ogd_dirs", type=int, default=50)
    p.add_argument("--ong_whiten", action="store_true")
    p.add_argument("--out", default=None)
    p.add_argument("--sep", type=float, default=0.7,
                   help="synthetic cluster separation (smaller = harder, more "
                        "forgetting); ignored for non-synthetic benchmarks")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device(args.device)

    if args.benchmark == "split_cifar100":
        n_classes = 100
        stream_kw = dict(n_tasks=args.n_tasks)
    else:
        n_classes = 10
        stream_kw = dict(n_tasks=args.n_tasks, seed=args.seed)
        if args.benchmark == "synthetic":
            stream_kw["sep"] = args.sep

    results = {}
    for method in args.methods:
        print(f"\n=== {method} on {args.benchmark} ({args.n_tasks} tasks) ===")
        torch.manual_seed(args.seed)
        tasks = data.build_stream(args.benchmark, **stream_kw)
        model = make_model(args.benchmark, n_classes, device)
        strat = build_strategy(method, model, device=device,
                               **method_kwargs(method, args))
        R = run_stream(model, tasks, strat, lr=args.lr, epochs=args.epochs,
                       device=device)
        s = summarize(R)
        s["state_kb"] = strat.state_bytes() / 1024
        results[method] = {"metrics": s, "R": R}
        print(f"  -> avg_acc {s['avg_acc']:.3f} | forgetting {s['forgetting']:.3f} "
              f"| bwt {s['bwt']:.3f} | state {s['state_kb']:.1f} KB")

    print("\n==== summary ====")
    print(f"{'method':>16s} | {'avg_acc':>8s} | {'forget':>8s} | "
          f"{'bwt':>8s} | {'state_KB':>9s}")
    for m, r in results.items():
        s = r["metrics"]
        print(f"{m:>16s} | {s['avg_acc']:8.3f} | {s['forgetting']:8.3f} | "
              f"{s['bwt']:8.3f} | {s['state_kb']:9.1f}")

    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
