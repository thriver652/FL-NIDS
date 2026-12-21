"""
Federated learning core (Section III of the paper).

  for every communication round t:
    1. the server sends the global weights w_t to the participating clients
    2. each client k runs LocalTrain(w_t, D_k) -> w_{t+1}^(k)        (local MLP training)
    3. the server aggregates the received weights
         FedAvg : w_{t+1}    = sum_k (n_k / N) * w_{t+1}^(k)          (sample-weighted mean)
         Median : w_{t+1}[j] = median_k ( w_{t+1}^(k)[j] )           (coordinate-wise)

Robustness settings: IID / non-IID data, label-flipping clients, client dropout,
and optional update clipping + Gaussian noise (Section IV-D).
"""
import time

import numpy as np
import torch

from .metrics import compute_metrics
from .model import build_mlp, eval_loss, get_flat, n_params, predict, predict_proba, set_flat, train_local


class Cancelled(Exception):
    """Raised when the user presses Stop."""


def _check(should_stop):
    if should_stop and should_stop():
        raise Cancelled()


# ------------------------------------------------------------------ attacks and client setup
def flip_labels(y, n_classes, fraction, mode, rng):
    """Label-flipping attack: a malicious client trains on corrupted labels."""
    y = y.copy()
    hit = rng.random(len(y)) < fraction
    if mode == "random":  # any other class
        y[hit] = (y[hit] + 1 + rng.integers(0, n_classes - 1, hit.sum())) % n_classes
    else:  # 'shift': class c becomes c+1
        y[hit] = (y[hit] + 1) % n_classes
    return y


def build_clients(data, parts, attack, seed):
    """Each client's private dataset; malicious clients get flipped labels."""
    malicious = set(attack.get("malicious") or [])
    n_classes = len(data["classNames"])
    clients = []
    for k, idx in enumerate(parts):
        X, y = data["Xtr"][idx], data["ytr"][idx]
        is_mal = k in malicious
        if is_mal:
            y = flip_labels(y, n_classes, attack.get("flipFraction", 1.0), attack.get("flipMode", "shift"),
                            np.random.default_rng(seed + 31 * (k + 1)))
        clients.append({"id": k, "X": X, "y": y, "n": len(y), "malicious": is_mal})
    return clients


def participation_schedule(n_clients, rounds, dropout_rate, seed):
    """Which clients take part in each round (the others drop out). Same seed => same schedule."""
    rng = np.random.default_rng(seed + 999)
    schedule = []
    for _ in range(rounds):
        on = [k for k in range(n_clients) if rng.random() >= dropout_rate]
        schedule.append(on or [int(rng.integers(n_clients))])  # at least one client must participate
    return schedule


# ------------------------------------------------------------------ aggregation rules
def aggregate_fedavg(updates, weights):
    w = torch.tensor(weights, dtype=torch.float32)
    return (torch.stack(updates) * (w / w.sum()).unsqueeze(1)).sum(dim=0)


def aggregate_median(updates):
    """Coordinate-wise median (average of the two middle values for an even number of clients)."""
    return torch.quantile(torch.stack(updates), 0.5, dim=0) if len(updates) > 1 else updates[0].clone()


def protect_update(w, global_w, clip_norm, noise_std, seed):
    """Optional: clip the update norm and add Gaussian noise (not a formal DP guarantee)."""
    delta = w - global_w
    norm = delta.norm().item()
    if clip_norm > 0 and norm > clip_norm:
        delta = delta * (clip_norm / norm)
    if noise_std > 0:
        delta = delta + torch.randn(delta.shape, generator=torch.Generator().manual_seed(int(seed))) * noise_std
    return global_w + delta


# ------------------------------------------------------------------ training procedures
def _evaluate(model, test, class_names):
    m = compute_metrics(test["y"], predict(model, test["X"]), class_names)
    m["loss"] = eval_loss(model, test["X"], test["y"])
    return m


def run_federated(clients, test, d, class_names, algorithm, cfg, attack, on_round=None, should_stop=None):
    if algorithm not in ("fedavg", "median"):
        raise ValueError("Aggregation must be 'fedavg' or 'median'.")
    t0 = time.time()
    seed = int(cfg["seed"])
    global_model = build_mlp(d, cfg["hidden"], len(class_names), seed)
    local_model = build_mlp(d, cfg["hidden"], len(class_names), seed)
    global_w = get_flat(global_model)
    schedule = participation_schedule(len(clients), cfg["rounds"], attack.get("dropoutRate", 0), seed)
    history, uploads = [], 0

    for r in range(cfg["rounds"]):
        updates, weights, losses = [], [], []
        for k in schedule[r]:
            _check(should_stop)
            c = clients[k]
            set_flat(local_model, global_w.clone())                     # 1. download global model
            ep_losses = train_local(local_model, c["X"], c["y"], cfg["localEpochs"], cfg["lr"],
                                    cfg["batchSize"], seed * 7919 + r * 131 + k)  # 2. local training
            w = get_flat(local_model)
            if cfg.get("clipNorm", 0) > 0 or cfg.get("noiseStd", 0) > 0:
                w = protect_update(w, global_w, cfg.get("clipNorm", 0), cfg.get("noiseStd", 0), seed * 104729 + r * 977 + k)
            updates.append(w)
            weights.append(c["n"])
            losses.append(ep_losses[-1])
        uploads += len(updates)
        # 3. server aggregation
        global_w = aggregate_median(updates) if algorithm == "median" else aggregate_fedavg(updates, weights)
        # how far each client's model is from the new global model (poisoned updates stand out)
        client_dist = {str(k): float((u - global_w).norm()) for k, u in zip(schedule[r], updates)}

        set_flat(global_model, global_w.clone())
        m = _evaluate(global_model, test, class_names)
        rec = {
            "round": r + 1, "test_loss": m["loss"], "accuracy": m["accuracy"], "f1_macro": m["f1_macro"],
            "train_loss": float(np.average(losses, weights=weights)),
            "participants": schedule[r], "n_participants": len(schedule[r]),
            "client_dist": client_dist,
        }
        history.append(rec)
        if on_round:
            on_round(rec)

    bytes_per_model = n_params(global_model) * 4  # float32
    return {
        "algorithm": algorithm, "history": history, "metrics": _evaluate(global_model, test, class_names),
        "payload": {"n_params": n_params(global_model), "bytes_per_model": bytes_per_model,
                    # each participant downloads the global model and uploads its update
                    "total_bytes": bytes_per_model * uploads * 2, "uploads": uploads},
        "duration_s": time.time() - t0,
        "_model": global_model,  # kept in memory for live detection, never stored as JSON
    }


def run_centralized(data, test, cfg, on_epoch=None, should_stop=None):
    """Baseline 1: one MLP trained on ALL (clean) training data pooled together."""
    t0 = time.time()
    class_names = data["classNames"]
    model = build_mlp(data["d"], cfg["hidden"], len(class_names), int(cfg["seed"]))
    epochs = cfg["rounds"] * cfg["localEpochs"]  # same number of passes over the data as FL
    history = []
    for e in range(epochs):
        _check(should_stop)
        (loss,) = train_local(model, data["Xtr"], data["ytr"], 1, cfg["lr"], cfg["batchSize"], int(cfg["seed"]) * 31 + e)
        m = _evaluate(model, test, class_names)
        history.append({"epoch": e + 1, "train_loss": loss, "test_loss": m["loss"],
                        "accuracy": m["accuracy"], "f1_macro": m["f1_macro"]})
        if on_epoch:
            on_epoch(e + 1, epochs)
    return {"algorithm": "centralized", "history": history, "metrics": _evaluate(model, test, class_names),
            "duration_s": time.time() - t0}


def run_local_ensemble(clients, test, d, class_names, cfg, on_client=None, should_stop=None):
    """Baseline 2: every client trains alone; the prediction is the average of all client models."""
    t0 = time.time()
    probs_sum = np.zeros((len(test["y"]), len(class_names)), dtype=np.float32)
    local_acc = []
    for k, c in enumerate(clients):
        _check(should_stop)
        model = build_mlp(d, cfg["hidden"], len(class_names), int(cfg["seed"]) + k + 1)
        train_local(model, c["X"], c["y"], cfg["rounds"] * cfg["localEpochs"], cfg["lr"], cfg["batchSize"],
                    int(cfg["seed"]) * 17 + k)
        probs = predict_proba(model, test["X"])
        probs_sum += probs
        local_acc.append(compute_metrics(test["y"], probs.argmax(1), class_names)["accuracy"])
        if on_client:
            on_client(k + 1, len(clients))
    return {"algorithm": "local_ensemble", "metrics": compute_metrics(test["y"], probs_sum.argmax(1), class_names),
            "local_accuracies": local_acc, "duration_s": time.time() - t0}
