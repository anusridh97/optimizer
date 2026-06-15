"""
data.py -- continual-learning task streams.

A "task stream" is a list of Task(train_loader, test_loader).  Three builders:

  permuted_mnist(n_tasks)   : fixed random pixel permutation per task (MNIST).
  split_cifar100(n_tasks)   : disjoint 100/n_tasks class groups (CIFAR-100).
  synthetic(n_tasks)        : permuted random tensors -- needs NO download, so
                              the whole pipeline is runnable offline (smoke test).

permuted_mnist / split_cifar100 require torchvision + a one-time dataset
download; synthetic does not.
"""

from dataclasses import dataclass
import torch
from torch.utils.data import DataLoader, TensorDataset


@dataclass
class Task:
    train: DataLoader
    test: DataLoader
    name: str


def _loaders(xtr, ytr, xte, yte, batch_size, name):
    tr = DataLoader(TensorDataset(xtr, ytr), batch_size=batch_size, shuffle=True)
    te = DataLoader(TensorDataset(xte, yte), batch_size=256, shuffle=False)
    return Task(tr, te, name)


def synthetic(n_tasks=5, n_train=2000, n_test=500, dim=784, n_classes=10,
              batch_size=64, seed=0, sep=0.7, noise=1.0):
    """Permuted class-conditional clusters: a download-free permuted-MNIST analogue.

    A single canonical dataset is drawn once -- each class is a Gaussian cluster
    around a random prototype (x = sep * proto[y] + noise * eps) so train and
    test share the same class structure and the task genuinely *generalizes*
    (unlike argmax(noise @ W), which a network can only memorize).  Each task t
    applies a fixed random permutation of the input dimensions (task 0 is the
    identity), exactly like permuted MNIST, so a model tuned for one task's pixel
    layout interferes with the others -- making catastrophic forgetting real and
    measurable.  ``sep`` controls cluster separation (task difficulty); larger is
    easier.  Needs no torchvision and runs offline.
    """
    g = torch.Generator().manual_seed(seed)
    proto = torch.randn(n_classes, dim, generator=g) * sep
    ytr = torch.randint(0, n_classes, (n_train,), generator=g)
    yte = torch.randint(0, n_classes, (n_test,), generator=g)
    base_tr = proto[ytr] + noise * torch.randn(n_train, dim, generator=g)
    base_te = proto[yte] + noise * torch.randn(n_test, dim, generator=g)
    tasks = []
    for t in range(n_tasks):
        perm = torch.arange(dim) if t == 0 else torch.randperm(dim, generator=g)
        tasks.append(_loaders(base_tr[:, perm], ytr, base_te[:, perm], yte,
                              batch_size, f"syn{t}"))
    return tasks


def permuted_mnist(n_tasks=5, batch_size=64, root="./data", seed=0,
                   subset=None):
    from torchvision import datasets, transforms
    tf = transforms.Compose([transforms.ToTensor()])
    tr = datasets.MNIST(root, train=True, download=True, transform=tf)
    te = datasets.MNIST(root, train=False, download=True, transform=tf)
    Xtr = tr.data.float().reshape(len(tr), -1) / 255.0
    Ytr = tr.targets
    Xte = te.data.float().reshape(len(te), -1) / 255.0
    Yte = te.targets
    if subset is not None:
        Xtr, Ytr = Xtr[:subset], Ytr[:subset]
    g = torch.Generator().manual_seed(seed)
    tasks = []
    for t in range(n_tasks):
        perm = torch.arange(784) if t == 0 else torch.randperm(784, generator=g)
        tasks.append(_loaders(Xtr[:, perm], Ytr, Xte[:, perm], Yte,
                              batch_size, f"pmnist{t}"))
    return tasks


def split_cifar100(n_tasks=10, batch_size=64, root="./data"):
    from torchvision import datasets, transforms
    tf = transforms.Compose([transforms.ToTensor()])
    tr = datasets.CIFAR100(root, train=True, download=True, transform=tf)
    te = datasets.CIFAR100(root, train=False, download=True, transform=tf)
    Xtr = torch.stack([tr[i][0] for i in range(len(tr))])
    Ytr = torch.tensor(tr.targets)
    Xte = torch.stack([te[i][0] for i in range(len(te))])
    Yte = torch.tensor(te.targets)
    per = 100 // n_tasks
    tasks = []
    for t in range(n_tasks):
        lo, hi = t * per, (t + 1) * per
        mtr = (Ytr >= lo) & (Ytr < hi)
        mte = (Yte >= lo) & (Yte < hi)
        tasks.append(_loaders(Xtr[mtr], Ytr[mtr], Xte[mte], Yte[mte],
                              batch_size, f"cifar{t}"))
    return tasks


def build_stream(name, **kw):
    return {"synthetic": synthetic,
            "permuted_mnist": permuted_mnist,
            "split_cifar100": split_cifar100}[name](**kw)
