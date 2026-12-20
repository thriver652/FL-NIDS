"""
Split the training samples among federated clients.

  IID     : each class is shuffled and dealt out evenly -> every client has the same class mix.
  non-IID : label skew with a Dirichlet(alpha) distribution per class.
            small alpha (0.1) = very skewed clients, large alpha (10) = almost IID.
"""
import numpy as np


def partition_data(y, n_classes, n_clients, mode="iid", alpha=0.3, seed=42, min_size=10):
    """Returns a list with one array of training-sample indices per client."""
    if not 2 <= n_clients <= 10:
        raise ValueError("Number of clients must be between 2 and 10.")
    if len(y) < n_clients * min_size:
        raise ValueError("Not enough training samples for that many clients.")
    if mode not in ("iid", "non_iid"):
        raise ValueError("Distribution must be 'iid' or 'non_iid'.")
    if mode == "non_iid" and not alpha > 0:
        raise ValueError("Dirichlet alpha must be greater than 0.")
    rng = np.random.default_rng(seed)
    by_class = [np.flatnonzero(y == c) for c in range(n_classes)]

    def deal(proportions_for):
        parts = [[] for _ in range(n_clients)]
        for idx in by_class:
            idx = rng.permutation(idx)
            cuts = (np.cumsum(proportions_for())[:-1] * len(idx)).round().astype(int)
            for k, chunk in enumerate(np.split(idx, cuts)):
                parts[k].extend(chunk.tolist())
        return [np.array(sorted(p), dtype=np.int64) for p in parts]

    if mode == "iid":
        return deal(lambda: np.full(n_clients, 1 / n_clients))

    for _ in range(200):  # retry until every client gets at least min_size samples
        parts = deal(lambda: rng.dirichlet(np.full(n_clients, alpha)))
        if min(len(p) for p in parts) >= min_size:
            return parts
    raise ValueError("Could not create non-IID partitions with enough samples per client. "
                     "Try a larger alpha or fewer clients.")


def distribution_matrix(y, parts, n_classes):
    """clients x classes table of sample counts (for the distribution chart)."""
    return [np.bincount(y[p], minlength=n_classes).tolist() for p in parts]
