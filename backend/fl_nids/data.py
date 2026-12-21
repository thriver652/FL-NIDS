"""
Dataset loading, statistics and preprocessing (Section III-B of the paper).

prepare_dataset() pipeline:
  1. drop rows with a missing label, remove very rare classes, subsample large files
  2. stratified train / test split (the test set is held out by the server)
  3. handle missing values     (median / mean / drop rows)     - fitted on TRAIN only
  4. encode categorical cols   (one-hot)                       - fitted on TRAIN only
  5. normalise numeric cols    (standard / min-max / none)     - fitted on TRAIN only
Fitting on the training split only avoids leaking test information into the model.
"""
import io

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, StandardScaler

MAX_CATEGORIES = 30
MAX_CLASSES = 30
MIN_CLASS_SAMPLES = 10
MISSING_TOKENS = ["", "na", "n/a", "nan", "null", "none", "?", "inf", "-inf", "infinity", "-infinity"]


class DataError(ValueError):
    """A problem with the user's data, shown as a friendly message in the UI."""


# ----------------------------------------------------------------------------- loading
SAMPLE_CLASSES = ["Benign", "DoS", "PortScan", "BruteForce", "Botnet"]
CLASS_PROBS = [0.55, 0.15, 0.12, 0.10, 0.08]
# [log-mean, log-sigma] of a log-normal per class: Benign, DoS, PortScan, BruteForce, Botnet
PROFILES = {
    "flow_duration": [[3.0, 1.3], [1.8, 1.0], [0.6, 0.8], [2.6, 0.9], [3.4, 0.8]],
    "fwd_packets": [[2.3, 0.9], [4.3, 0.7], [0.8, 0.5], [2.5, 0.6], [2.0, 0.6]],
    "bwd_packets": [[2.2, 0.9], [0.6, 0.8], [0.3, 0.5], [2.4, 0.6], [1.8, 0.6]],
    "fwd_bytes": [[6.5, 1.3], [7.8, 0.9], [4.2, 0.6], [6.0, 0.7], [5.6, 0.8]],
    "bwd_bytes": [[7.0, 1.4], [4.0, 1.2], [3.5, 0.8], [6.2, 0.8], [5.4, 0.9]],
    "flow_rate": [[2.0, 1.2], [5.0, 1.0], [4.6, 0.9], [2.9, 0.8], [1.7, 0.8]],
    "syn_flag_count": [[0.2, 0.5], [1.9, 0.6], [1.6, 0.5], [0.9, 0.5], [0.3, 0.5]],
    "ack_flag_count": [[1.8, 0.8], [0.3, 0.6], [0.2, 0.4], [1.6, 0.6], [1.5, 0.6]],
    "unique_dst_ports": [[0.7, 0.8], [0.5, 0.6], [4.8, 0.7], [0.4, 0.4], [0.9, 0.6]],
    "failed_logins": [[-1.0, 0.6], [-1.2, 0.5], [-1.0, 0.5], [2.2, 0.8], [-0.8, 0.6]],
    "iat_mean": [[2.5, 1.1], [-1.0, 1.0], [-0.5, 0.9], [1.4, 0.8], [3.8, 0.7]],
    "active_connections": [[1.5, 0.9], [4.0, 0.8], [3.2, 0.8], [2.0, 0.7], [1.9, 0.7]],
}
PROTOCOLS = ["TCP", "UDP", "ICMP"]
PROTOCOL_PROBS = [[0.65, 0.3, 0.05], [0.5, 0.2, 0.3], [0.9, 0.07, 0.03], [0.98, 0.01, 0.01], [0.7, 0.25, 0.05]]
SERVICES = ["http", "https", "dns", "ssh", "ftp", "other"]
SERVICE_PROBS = [
    [0.3, 0.3, 0.2, 0.05, 0.05, 0.1], [0.45, 0.3, 0.1, 0.02, 0.02, 0.11], [0.15, 0.15, 0.1, 0.15, 0.15, 0.3],
    [0.02, 0.02, 0.01, 0.55, 0.35, 0.05], [0.2, 0.3, 0.25, 0.03, 0.02, 0.2],
]


def generate_sample(n_rows=6000, seed=42, missing_rate=0.02, overlap=0.06):
    """Synthetic network-traffic flows (used when CIC-IDS2017 is not available).

    5 classes with overlapping feature distributions (so accuracy is not trivially 100%),
    a few missing values and two categorical columns to exercise every preprocessing step.
    """
    rng = np.random.default_rng(seed)
    labels = rng.choice(len(SAMPLE_CLASSES), size=n_rows, p=CLASS_PROBS)
    # a few rows are drawn from another class's profile -> overlap between benign and attack traffic
    profile = np.where(rng.random(n_rows) < overlap, rng.integers(0, len(SAMPLE_CLASSES), n_rows), labels)

    df = pd.DataFrame()
    for name, params in PROFILES.items():
        p = np.array(params)
        df[name] = np.round(np.exp(p[profile, 0] + p[profile, 1] * rng.standard_normal(n_rows)), 3)
    df["protocol"] = [PROTOCOLS[rng.choice(3, p=PROTOCOL_PROBS[k])] for k in profile]
    df["service"] = [SERVICES[rng.choice(6, p=SERVICE_PROBS[k])] for k in profile]
    df["label"] = [SAMPLE_CLASSES[k] for k in labels]

    for col in ["flow_duration", "fwd_bytes", "iat_mean", "service"]:  # inject missing values
        df.loc[rng.random(n_rows) < missing_rate, col] = np.nan
    return df


def read_csv(raw: bytes, min_rows=50) -> pd.DataFrame:
    """Reads an uploaded CSV and converts mostly-numeric columns to numbers."""
    try:
        df = pd.read_csv(io.BytesIO(raw), na_values=MISSING_TOKENS, keep_default_na=True,
                         skipinitialspace=True, low_memory=False, encoding_errors="replace")
    except Exception as exc:  # noqa: BLE001 - any parser error becomes a user message
        raise DataError(f"Could not read the CSV file: {exc}") from exc
    df.columns = [str(c).strip() for c in df.columns]
    if df.shape[1] < 2:
        raise DataError("The CSV needs at least 2 columns (features + a target label).")
    if len(df) < min_rows:
        raise DataError(f"The CSV needs at least {min_rows} rows.")
    if df.columns.duplicated().any():
        raise DataError("The CSV has duplicate column names. Please rename them.")

    for col in df.columns:
        if df[col].dtype == object:
            num = pd.to_numeric(df[col], errors="coerce")
            non_empty = df[col].notna().sum()
            if non_empty and num.notna().sum() / non_empty >= 0.95:
                df[col] = num
            else:
                df[col] = df[col].astype("string").str.strip().astype(object).where(df[col].notna(), None)
    return df.replace([np.inf, -np.inf], np.nan)


def column_type(series: pd.Series) -> str:
    return "numeric" if pd.api.types.is_numeric_dtype(series) else "categorical"


def suggest_target(df: pd.DataFrame) -> str:
    known = ["label", "class", "attack", "attack_cat", "target", "category"]
    for c in df.columns:
        if c.lower() in known:
            return c
    return df.columns[-1]


def _clean(v):
    """JSON-safe value for previews and statistics."""
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return None
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return None if not np.isfinite(v) else float(v)
    return v


def describe(df: pd.DataFrame, name: str) -> dict:
    """Column list + preview rows sent to the Dataset page."""
    preview = df.head(12).astype(object).where(df.head(12).notna(), None)
    return {
        "name": name,
        "nRows": int(len(df)),
        "columns": [{"name": c, "type": column_type(df[c])} for c in df.columns],
        "preview": [[_clean(v) for v in row] for row in preview.itertuples(index=False)],
    }


def dataset_stats(df: pd.DataFrame, target: str) -> dict:
    info = []
    for c in df.columns:
        s = df[c]
        missing = int(s.isna().sum())
        base = {"name": c, "type": column_type(s), "missing": missing, "missing_pct": missing / len(df) * 100,
                "unique": int(s.nunique(dropna=True))}
        if base["type"] == "numeric":
            base.update(mean=_clean(s.mean()), std=_clean(s.std(ddof=0)), min=_clean(s.min()), max=_clean(s.max()))
        else:
            top = s.value_counts().head(3)
            base["top"] = [{"value": str(k), "count": int(v)} for k, v in top.items()]
        info.append(base)

    class_dist = None
    if target in df.columns:
        counts = df[target].dropna().astype(str).value_counts()
        if len(counts) <= 200:
            class_dist = [{"class": k, "count": int(v)} for k, v in counts.items()]
        else:
            class_dist = [{"class": "(too many values)", "count": int(len(counts))}] * 31  # flags "not a label"
    numeric = sum(1 for c in info if c["type"] == "numeric")
    return {
        "rows": int(len(df)), "columns": int(df.shape[1]), "numeric": numeric, "categorical": len(info) - numeric,
        "missingCells": int(df.isna().sum().sum()), "info": info, "classDistribution": class_dist,
    }


# ----------------------------------------------------------------------------- preprocessing
def prepare_dataset(df, target, missing_strategy="median", scaling="standard", test_size=0.2, max_rows=8000, seed=42):
    if target not in df.columns:
        raise DataError(f"Target column '{target}' was not found in the dataset.")
    if missing_strategy not in ("median", "mean", "drop"):
        raise DataError("Missing-value strategy must be median, mean or drop.")
    if scaling not in ("standard", "minmax", "none"):
        raise DataError("Scaling must be standard, minmax or none.")
    steps, warnings = [], []

    # ---- 1. valid rows, rare classes, subsampling
    df = df[df[target].notna()].copy()
    df[target] = df[target].astype(str)
    counts = df[target].value_counts()
    rare = counts[counts < MIN_CLASS_SAMPLES].index.tolist()
    if rare:
        df = df[~df[target].isin(rare)]
        warnings.append(f"Removed {len(rare)} class(es) with fewer than {MIN_CLASS_SAMPLES} samples: {', '.join(rare[:5])}")
    n_classes = df[target].nunique()
    if n_classes < 2:
        raise DataError(f"The target column needs at least 2 classes with {MIN_CLASS_SAMPLES}+ samples each.")
    if n_classes > MAX_CLASSES:
        raise DataError(f"Target '{target}' has {n_classes} classes - it looks like an ID or continuous column, not a class label.")

    if len(df) > max_rows:
        frac = max_rows / len(df)
        df = (df.groupby(target, group_keys=False)
                .apply(lambda g: g.sample(n=max(MIN_CLASS_SAMPLES, round(len(g) * frac)), random_state=seed)))
        steps.append(f"Subsampled to {len(df)} rows (stratified) to keep training fast.")

    class_names = sorted(df[target].unique().tolist())
    y_all = df[target].map({c: i for i, c in enumerate(class_names)}).to_numpy()
    steps.append(f"Encoded target '{target}' into {len(class_names)} classes.")

    # ---- feature columns: drop constant / ID-like columns
    features, dropped = [], []
    for c in df.columns:
        if c == target:
            continue
        nunique = df[c].nunique(dropna=True)
        if nunique <= 1:
            dropped.append(f"{c} (constant)")
        elif column_type(df[c]) == "categorical" and nunique > MAX_CATEGORIES:
            dropped.append(f"{c} (>{MAX_CATEGORIES} categories)")
        else:
            features.append(c)
    if dropped:
        warnings.append("Dropped columns: " + ", ".join(dropped))
    if not features:
        raise DataError("No usable feature columns remain after cleaning.")
    num_cols = [c for c in features if column_type(df[c]) == "numeric"]
    cat_cols = [c for c in features if c not in num_cols]
    X_all = df[features]

    # ---- 2. stratified split
    X_tr, X_te, y_tr, y_te = train_test_split(X_all, y_all, test_size=test_size, stratify=y_all, random_state=seed)
    steps.append(f"Stratified split: {len(y_tr)} train / {len(y_te)} test rows.")

    # ---- 3. missing values
    n_missing = int(X_all.isna().sum().sum())
    if missing_strategy == "drop":
        keep_tr, keep_te = X_tr.notna().all(axis=1).to_numpy(), X_te.notna().all(axis=1).to_numpy()
        X_tr, y_tr, X_te, y_te = X_tr[keep_tr], y_tr[keep_tr], X_te[keep_te], y_te[keep_te]
        steps.append(f"Dropped rows containing missing values ({n_missing} missing cells).")
    else:
        steps.append(f"Filled {n_missing} missing cells ({missing_strategy} for numeric, most frequent for categorical).")
    if len(y_tr) < 20 or len(y_te) < 5:
        raise DataError("Too few rows left after handling missing values.")

    # ---- 4 + 5. imputation, one-hot encoding and scaling, fitted on the training split only
    num_steps = [("impute", SimpleImputer(strategy="median" if missing_strategy == "drop" else missing_strategy))]
    if scaling == "standard":
        num_steps.append(("scale", StandardScaler()))
    elif scaling == "minmax":
        num_steps.append(("scale", MinMaxScaler()))
    cat_pipe = Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                         ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))])
    transformer = ColumnTransformer([("num", Pipeline(num_steps), num_cols), ("cat", cat_pipe, cat_cols)])
    Xtr = transformer.fit_transform(X_tr.astype({c: object for c in cat_cols}))
    Xte = transformer.transform(X_te.astype({c: object for c in cat_cols}))
    Xtr = np.clip(np.asarray(Xtr, dtype=np.float32), -10, 10)  # clip heavy tails for stable SGD
    Xte = np.clip(np.asarray(Xte, dtype=np.float32), -10, 10)
    if cat_cols:
        steps.append(f"One-hot encoded {len(cat_cols)} categorical column(s): {', '.join(cat_cols)}.")
    if scaling != "none" and num_cols:
        steps.append(f"Normalised {len(num_cols)} numeric column(s) with {scaling} scaling.")

    feature_names = [str(n).split("__", 1)[-1] for n in transformer.get_feature_names_out()]
    dist = lambda y: np.bincount(y, minlength=len(class_names)).tolist()  # noqa: E731
    data = {"Xtr": Xtr, "ytr": y_tr.astype(np.int64), "Xte": Xte, "yte": y_te.astype(np.int64),
            "d": Xtr.shape[1], "classNames": class_names, "featureNames": feature_names,
            # kept so new traffic can be transformed exactly like the training data (live detection)
            "transformer": transformer, "features": features, "catCols": cat_cols, "target": target,
            "Xte_raw": X_te.reset_index(drop=True)}
    summary = {
        "target": target, "missingStrategy": missing_strategy, "scaling": scaling,
        "trainRows": int(len(y_tr)), "testRows": int(len(y_te)), "nFeatures": int(Xtr.shape[1]),
        "nClasses": len(class_names), "classNames": class_names,
        "trainDistribution": dist(y_tr), "testDistribution": dist(y_te), "steps": steps, "warnings": warnings,
    }
    return data, summary
