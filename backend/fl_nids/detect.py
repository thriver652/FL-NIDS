"""
Live intrusion detection with the trained global model.

New flows go through the SAME fitted preprocessing (imputer, one-hot encoder, scaler) as the
training data, then the federated MLP predicts a class and a confidence (softmax probability).
"""
import io

import numpy as np
import torch

from .data import DataError, read_csv
from .metrics import BENIGN_NAMES
from .model import predict_proba

MAX_ROWS = 500


def _is_benign(name):
    return str(name).strip().lower() in BENIGN_NAMES


def _transform(data, df):
    missing = [c for c in data["features"] if c not in df.columns]
    if missing:
        raise DataError(f"The CSV is missing {len(missing)} feature column(s) the model was trained on: "
                        f"{', '.join(missing[:8])}{' ...' if len(missing) > 8 else ''}")
    X = df[data["features"]].astype({c: object for c in data["catCols"]})
    return np.clip(np.asarray(data["transformer"].transform(X), dtype=np.float32), -10, 10)


def _rows(model, data, X, raw, actual=None):
    probs = predict_proba(model, X)
    pred = probs.argmax(1)
    names = data["classNames"]
    shown = [c for c in data["features"]][:4]
    rows = []
    for i in range(len(pred)):
        p = names[pred[i]]
        row = {
            "id": i + 1, "predicted": p, "confidence": float(probs[i, pred[i]]), "is_attack": not _is_benign(p),
            "probs": {names[c]: float(probs[i, c]) for c in range(len(names))},
            "features": {c: (None if raw.iloc[i][c] is None or (isinstance(raw.iloc[i][c], float) and np.isnan(raw.iloc[i][c]))
                             else (round(float(raw.iloc[i][c]), 3) if isinstance(raw.iloc[i][c], (int, float, np.number)) else str(raw.iloc[i][c])))
                         for c in shown},
        }
        if actual is not None:
            row["actual"] = actual[i]
            row["correct"] = actual[i] == p
        rows.append(row)
    counts = {n: int((pred == c).sum()) for c, n in enumerate(names)}
    summary = {"total": len(rows), "flagged": sum(r["is_attack"] for r in rows), "counts": counts,
               "featureColumns": shown, "hasBenignClass": any(_is_benign(n) for n in names)}
    if actual is not None:
        summary["accuracy"] = float(np.mean([r["correct"] for r in rows])) if rows else None
    return rows, summary


def detect_test_sample(model, data, n=25, seed=None):
    """Picks random flows from the held-out test set (never seen in training)."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(data["yte"]), size=min(n, len(data["yte"])), replace=False)
    actual = [data["classNames"][k] for k in data["yte"][idx]]
    return _rows(model, data, data["Xte"][idx], data["Xte_raw"].iloc[idx].reset_index(drop=True), actual)


def detect_csv(model, data, raw: bytes):
    df = read_csv(raw, min_rows=1) if len(raw) else None
    if df is None or not len(df):
        raise DataError("The CSV has no rows.")
    df = df.head(MAX_ROWS).reset_index(drop=True)
    X = _transform(data, df)
    actual = None
    if data["target"] in df.columns:
        actual = [None if v is None else str(v) for v in df[data["target"]]]
        if any(a is None for a in actual):
            actual = None
    rows, summary = _rows(model, data, X, df, actual)
    summary["truncated"] = len(df) >= MAX_ROWS
    return rows, summary


def export_model(model, data, info):
    """A .pt file with the weights plus everything needed to rebuild and use the model."""
    buf = io.BytesIO()
    torch.save({"state_dict": model.state_dict(), "class_names": data["classNames"],
                "feature_names": data["featureNames"], "input_dim": data["d"], "info": info}, buf)
    return buf.getvalue()
