"""
metrics.py -- standard continual-learning metrics from the accuracy matrix.

R is (T, T): R[i, j] = test accuracy on task j after training through task i
(only j <= i is defined).  From R (lopezpaz2017gem):

  average_accuracy : mean over tasks of the final-row accuracy  R[T-1, j].
  forgetting       : mean over j<T-1 of  max_{i>=j} R[i, j] - R[T-1, j]
                     (how much was lost relative to the best it ever was).
  bwt              : backward transfer, mean over j<T-1 of  R[T-1, j] - R[j, j]
                     (negative => forgetting; positive => later tasks helped).
"""


def average_accuracy(R):
    T = len(R)
    return sum(R[T - 1][j] for j in range(T)) / T


def forgetting(R):
    T = len(R)
    if T < 2:
        return 0.0
    vals = []
    for j in range(T - 1):
        best = max(R[i][j] for i in range(j, T))
        vals.append(best - R[T - 1][j])
    return sum(vals) / len(vals)


def backward_transfer(R):
    T = len(R)
    if T < 2:
        return 0.0
    return sum(R[T - 1][j] - R[j][j] for j in range(T - 1)) / (T - 1)


def summarize(R):
    return {
        "avg_acc": average_accuracy(R),
        "forgetting": forgetting(R),
        "bwt": backward_transfer(R),
    }
