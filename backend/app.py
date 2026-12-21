"""
FL-NIDS backend (FastAPI).

Run:   uvicorn app:app --reload --port 8000        (from the backend/ folder)
Docs:  http://localhost:8000/docs                   (interactive API documentation)

The server keeps ONE demo session in memory (dataset -> preprocessed data -> client partitions)
and stores finished experiments in SQLite (backend/experiments.db).
If the React app has been built (npm run build), it is also served from http://localhost:8000.
"""
import os
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Literal, Optional

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from fl_nids.detect import detect_csv, detect_test_sample, export_model
from fl_nids.data import DataError, dataset_stats, describe, generate_sample, prepare_dataset, read_csv, suggest_target
from fl_nids.jobs import JobManager
from fl_nids.model import parse_hidden
from fl_nids.partition import distribution_matrix, partition_data
from fl_nids.store import ExperimentStore

BASE = Path(__file__).resolve().parent
DIST = BASE.parent / "dist"
MAX_UPLOAD_MB = 100

app = FastAPI(title="FL-NIDS API", version="2.0.0",
              description="Federated Learning-Based Network Intrusion Detection with Robust Model Aggregation")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])

store = ExperimentStore(os.environ.get("FLNIDS_DB", str(BASE / "experiments.db")))
jobs = JobManager()


class Session:
    """Everything the user has set up so far (single-user demo)."""
    df = None          # raw pandas DataFrame
    name = ""          # file name
    target = ""
    data = None        # preprocessed arrays (Xtr, ytr, Xte, yte, ...)
    summary = None     # preprocessing summary shown in the UI
    parts = None       # list of index arrays, one per client
    matrix = None      # clients x classes counts
    clients_cfg = None
    model = None       # latest trained federated global model (for live detection)
    model_data = None  # the preprocessed dataset that model was trained on
    model_info = None


S = Session()


# ------------------------------------------------------------------ request models
class SampleReq(BaseModel):
    rows: int = Field(6000, ge=500, le=30000)
    seed: int = 42


class TargetReq(BaseModel):
    target: str


class PrepareReq(BaseModel):
    target: str
    missingStrategy: Literal["median", "mean", "drop"] = "median"
    scaling: Literal["standard", "minmax", "none"] = "standard"
    testSize: float = Field(0.2, ge=0.05, le=0.5)
    maxRows: int = Field(8000, ge=500, le=200000)
    seed: int = 42


class ClientsReq(BaseModel):
    numClients: int = Field(5, ge=3, le=5)
    distribution: Literal["iid", "non_iid"] = "iid"
    alpha: float = Field(0.3, gt=0, le=100)
    seed: int = 42


class TrainCfg(BaseModel):
    algorithm: Literal["fedavg", "median"] = "fedavg"
    rounds: int = Field(10, ge=1, le=100)
    localEpochs: int = Field(2, ge=1, le=20)
    lr: float = Field(0.05, gt=0, le=1)
    batchSize: int = Field(64, ge=8, le=512)
    hidden: str = "64,32"
    seed: int = 42
    clipNorm: float = Field(0, ge=0)
    noiseStd: float = Field(0, ge=0)


class AttackCfg(BaseModel):
    malicious: List[int] = []
    flipFraction: float = Field(1.0, ge=0, le=1)
    flipMode: Literal["shift", "random"] = "shift"
    dropoutRate: float = Field(0, ge=0, le=0.9)


class SweepCfg(BaseModel):
    param: Literal["malicious", "dropout"]
    values: List[float]


class DetectReq(BaseModel):
    n: int = Field(25, ge=1, le=200)
    seed: Optional[int] = None


class JobReq(BaseModel):
    kind: Literal["train", "compare", "sweep"]
    label: str = ""
    train: TrainCfg = TrainCfg()
    attack: AttackCfg = AttackCfg()
    sweep: Optional[SweepCfg] = None


def bad(msg, code=400):
    raise HTTPException(status_code=code, detail=msg)


def strip_private(obj):
    """Removes in-memory-only entries (keys starting with '_', e.g. the torch model) before saving JSON."""
    if isinstance(obj, dict):
        return {k: strip_private(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, list):
        return [strip_private(v) for v in obj]
    return obj


# ------------------------------------------------------------------ session helpers
def dataset_payload():
    if S.df is None:
        return None
    return {**describe(S.df, S.name), "target": S.target, "stats": dataset_stats(S.df, S.target)}


def partition_payload():
    if S.parts is None:
        return None
    return {"cfg": S.clients_cfg, "sizes": [len(p) for p in S.parts], "matrix": S.matrix}


def state_payload():
    return {"dataset": dataset_payload(), "prepared": S.summary, "partition": partition_payload()}


def set_dataframe(df, name):
    S.df, S.name, S.target = df, name, suggest_target(df)
    S.data = S.summary = S.parts = S.matrix = S.clients_cfg = None


def do_prepare(req: PrepareReq):
    if S.df is None:
        bad("Load a dataset first.")
    try:
        S.data, S.summary = prepare_dataset(S.df, req.target, req.missingStrategy, req.scaling,
                                            req.testSize, req.maxRows, req.seed)
    except (DataError, ValueError) as exc:
        bad(str(exc))
    S.target = req.target
    S.parts = S.matrix = S.clients_cfg = None


def do_clients(req: ClientsReq):
    if S.data is None:
        bad("Prepare the dataset first (Dataset page).")
    try:
        parts = partition_data(S.data["ytr"], len(S.data["classNames"]), req.numClients,
                               req.distribution, req.alpha, req.seed)
    except ValueError as exc:
        bad(str(exc))
    S.parts, S.clients_cfg = parts, req.model_dump()
    S.matrix = distribution_matrix(S.data["ytr"], parts, len(S.data["classNames"]))


# ------------------------------------------------------------------ routes: status
@app.get("/api/health")
def health():
    return {"status": "ok", "torch": torch.__version__, "device": "cpu", "time": time.time()}


@app.get("/api/state")
def get_state():
    return state_payload()


# ------------------------------------------------------------------ routes: dataset
@app.post("/api/dataset/sample")
def load_sample(req: SampleReq):
    set_dataframe(generate_sample(req.rows, req.seed), f"synthetic_nids_{req.rows}.csv")
    return state_payload()


@app.get("/api/dataset/sample.csv")
def download_sample(rows: int = 6000, seed: int = 42):
    csv = generate_sample(min(max(rows, 500), 30000), seed).to_csv(index=False)
    return Response(csv, media_type="text/csv",
                    headers={"Content-Disposition": "attachment; filename=sample_network_traffic.csv"})


@app.post("/api/dataset/upload")
async def upload(file: UploadFile = File(...)):
    if not file.filename or not file.filename.lower().endswith(".csv"):
        bad("Please upload a .csv file.")
    raw = await file.read()
    if len(raw) > MAX_UPLOAD_MB * 1024 * 1024:
        bad(f"File is larger than {MAX_UPLOAD_MB} MB. Please upload a smaller sample of the dataset.")
    try:
        df = read_csv(raw)
    except DataError as exc:
        bad(str(exc))
    set_dataframe(df, file.filename)
    return state_payload()


@app.post("/api/dataset/target")
def set_target(req: TargetReq):
    if S.df is None:
        bad("Load a dataset first.")
    if req.target not in S.df.columns:
        bad(f"Column '{req.target}' does not exist.")
    S.target = req.target
    return {"target": S.target, "stats": dataset_stats(S.df, S.target)}


@app.post("/api/dataset/prepare")
def prepare(req: PrepareReq):
    do_prepare(req)
    return state_payload()


# ------------------------------------------------------------------ routes: clients
@app.post("/api/clients")
def create_clients(req: ClientsReq):
    do_clients(req)
    return state_payload()


@app.post("/api/quickstart")
def quickstart():
    """One-click demo: synthetic data -> preprocessing -> 5 IID clients."""
    set_dataframe(generate_sample(6000, 42), "synthetic_nids_6000.csv")
    do_prepare(PrepareReq(target=S.target))
    do_clients(ClientsReq())
    return state_payload()


# ------------------------------------------------------------------ routes: training jobs
@app.post("/api/jobs")
def start_job(req: JobReq):
    if jobs.running():
        bad("Another job is already running.", 409)
    if S.data is None:
        bad("Prepare a dataset first (Dataset page).")
    if S.parts is None:
        bad("Create the federated clients first (Clients page).")
    try:
        parse_hidden(req.train.hidden)
    except ValueError as exc:
        bad(str(exc))
    K = len(S.parts)
    if any(k < 0 or k >= K for k in req.attack.malicious):
        bad("A malicious client id does not exist. Re-select malicious clients.")
    if req.kind == "sweep" and (not req.sweep or not req.sweep.values):
        bad("A sweep needs a parameter and a list of values.")

    train, attack = req.train.model_dump(), req.attack.model_dump()
    label = req.label or {"train": f"Federated MLP ({'Median' if train['algorithm'] == 'median' else 'FedAvg'})",
                          "compare": "Model comparison", "sweep": "Attack study"}[req.kind]
    config = {"train": train, "attack": attack, "clients": S.clients_cfg}
    dataset_name = S.name

    data_used = S.data

    def on_done(result):
        if result["kind"] == "train":  # keep the trained global model for the Live Detection page
            S.model, S.model_data = result["_model"], data_used
        result = strip_private(result)
        exp = {"id": uuid.uuid4().hex[:10], "createdAt": datetime.now(timezone.utc).isoformat(),
               "kind": result["kind"], "label": label, "dataset": dataset_name, "config": config, "result": result}
        store.add(exp)
        if result["kind"] == "train":
            m = result["metrics"]
            S.model_info = {"experimentId": exp["id"], "label": label, "algorithm": train["algorithm"],
                            "trainedAt": exp["createdAt"], "dataset": dataset_name, "accuracy": m["accuracy"],
                            "f1_macro": m["f1_macro"], "classNames": data_used["classNames"],
                            "features": data_used["features"], "target": data_used["target"],
                            "malicious": attack["malicious"], "dropoutRate": attack["dropoutRate"]}
        return exp["id"]

    jobs.start(req.kind, label, on_done, data=S.data, parts=list(S.parts), attack=attack, train=train,
               sweep=req.sweep.model_dump() if req.sweep else None)
    return jobs.snapshot()


@app.get("/api/jobs/current")
def current_job():
    return jobs.snapshot()


@app.post("/api/jobs/cancel")
def cancel_job():
    jobs.cancel()
    return jobs.snapshot()


# ------------------------------------------------------------------ routes: live detection
def need_model():
    if S.model is None:
        bad("No trained model yet. Run federated training first (Federated Learning page).")


@app.get("/api/model")
def model_info():
    return S.model_info


@app.get("/api/model/download")
def model_download():
    need_model()
    name = f"fl_nids_{S.model_info['algorithm']}_global_model.pt"
    return Response(export_model(S.model, S.model_data, S.model_info), media_type="application/octet-stream",
                    headers={"Content-Disposition": f"attachment; filename={name}"})


@app.post("/api/detect/sample")
def detect_sample(req: DetectReq):
    need_model()
    rows, summary = detect_test_sample(S.model, S.model_data, req.n, req.seed)
    return {"source": "Held-out test set", "rows": rows, "summary": summary}


@app.post("/api/detect/upload")
async def detect_upload(file: UploadFile = File(...)):
    need_model()
    if not file.filename or not file.filename.lower().endswith(".csv"):
        bad("Please upload a .csv file.")
    try:
        rows, summary = detect_csv(S.model, S.model_data, await file.read())
    except (DataError, ValueError) as exc:
        bad(str(exc))
    return {"source": file.filename, "rows": rows, "summary": summary}


# ------------------------------------------------------------------ routes: experiments
@app.get("/api/experiments")
def list_experiments():
    return store.list()


@app.delete("/api/experiments/{exp_id}")
def delete_experiment(exp_id: str):
    store.delete(exp_id)
    return {"ok": True}


@app.delete("/api/experiments")
def clear_experiments():
    store.delete()
    return {"ok": True}


# ------------------------------------------------------------------ built frontend (optional)
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        f = DIST / path
        return FileResponse(f if path and f.is_file() else DIST / "index.html")
