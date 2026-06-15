"""
engine.py -- train a strategy over a task stream and return the accuracy matrix.

The loop wires the Strategy hooks (Section "base.py"):
  per batch :  loss = task_loss + strategy.penalty(model)
               loss.backward()
               strategy.transform_grads(model)        # surgery / preconditioning
               optimizer.step()
  per task  :  strategy.on_task_end(model, train_loader)  # consolidate / anchor
               evaluate on every task seen so far -> fill row of R.

The base optimiser is plain SGD with lr = eta for ALL methods, so the only
difference between methods is what they do in penalty / transform_grads /
on_task_end.  (The shared operator does its full preconditioned, penalised step
inside transform_grads.)
"""

import time
import torch
import torch.nn.functional as F


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred = model(x).argmax(1)
        correct += (pred == y).sum().item()
        total += y.numel()
    model.train()
    return correct / max(total, 1)


def run_stream(model, tasks, strategy, lr=0.1, epochs=1, device="cpu",
               log=True):
    model.to(device).train()
    optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    T = len(tasks)
    R = [[0.0] * T for _ in range(T)]
    t0 = time.time()

    for t, task in enumerate(tasks):
        for _ in range(epochs):
            for x, y in task.train:
                x, y = x.to(device), y.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = F.cross_entropy(model(x), y)
                pen = strategy.penalty(model)
                (loss + pen).backward()
                strategy.transform_grads(model)
                optimizer.step()

        strategy.on_task_end(model, task.train, device=device)

        for j in range(t + 1):
            R[t][j] = evaluate(model, tasks[j].test, device)
        if log:
            seen = R[t][:t + 1]
            print(f"  task {t:2d} ({task.name:>10s}) | "
                  f"acc so far {sum(seen)/len(seen):.3f} | "
                  f"state {strategy.state_bytes()/1024:.1f} KB | "
                  f"{time.time()-t0:.1f}s")
    return R
