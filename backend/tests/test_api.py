"""End-to-end API tests: run with `pytest -q` from the backend/ folder."""
import io
import sys
import time
from pathlib import Path

import numpy as np
import torch

import os, tempfile  # noqa: E401
os.environ["FLNIDS_DB"] = os.path.join(tempfile.mkdtemp(), "test.db")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient  # noqa: E402

import app as backend  # noqa: E402
from fl_nids.federated import aggregate_fedavg, aggregate_median, flip_labels  # noqa: E402
from fl_nids.partition import partition_data  # noqa: E402

client = TestClient(backend.app)
FAST = {"rounds": 3, "localEpochs": 1, "lr": 0.05, "batchSize": 64, "hidden": "32,16", "seed": 7}


def wait_job(timeout=120):
    t0 = time.time()
    while time.time() - t0 < timeout:
        j = client.get("/api/jobs/current").json()
        if j["status"] != "running":
            return j
        time.sleep(0.2)
    raise AssertionError("job timed out")


def test_aggregators():
    a, b, c = torch.tensor([1.0, 10.0]), torch.tensor([2.0, 20.0]), torch.tensor([100.0, -5.0])
    assert torch.allclose(aggregate_fedavg([a, b], [1, 3]), torch.tensor([1.75, 17.5]))
    assert torch.allclose(aggregate_median([a, b, c]), torch.tensor([2.0, 10.0]))  # outlier ignored
    assert torch.allclose(aggregate_median([a, b]), torch.tensor([1.5, 15.0]))


def test_label_flip_and_partition():
    y = np.array([0, 1, 2, 3] * 25)
    flipped = flip_labels(y, 4, 1.0, "shift", np.random.default_rng(0))
    assert (flipped == (y + 1) % 4).all()
    y = np.repeat(np.arange(4), 100)
    iid = partition_data(y, 4, 4, "iid")
    assert sum(len(p) for p in iid) == len(y)
    non = partition_data(y, 4, 4, "non_iid", alpha=0.1, seed=1)
    assert sorted(np.concatenate(non).tolist()) == list(range(len(y)))


def test_full_flow():
    assert client.get("/api/health").json()["status"] == "ok"
    st = client.post("/api/quickstart").json()
    assert st["prepared"]["nClasses"] == 5 and len(st["partition"]["sizes"]) == 5

    r = client.post("/api/jobs", json={"kind": "train", "train": {**FAST, "algorithm": "median"},
                                       "attack": {"malicious": [0], "dropoutRate": 0.2}})
    assert r.status_code == 200, r.text
    j = wait_job()
    assert j["status"] == "done", j
    assert len(j["history"]) == 3
    exp = client.get("/api/experiments").json()[0]
    assert exp["id"] == j["resultId"] and 0 < exp["result"]["metrics"]["accuracy"] <= 1
    assert len(exp["result"]["metrics"]["confusion"]) == 5

    r = client.post("/api/jobs", json={"kind": "compare", "train": FAST})
    assert wait_job()["status"] == "done"
    models = client.get("/api/experiments").json()[0]["result"]["models"]
    assert set(models) == {"centralized", "local_ensemble", "fedavg", "median"}

    r = client.post("/api/jobs", json={"kind": "sweep", "train": FAST, "sweep": {"param": "dropout", "values": [0, 0.5]}})
    assert wait_job()["status"] == "done"


def test_upload_and_errors():
    df = backend.generate_sample(800, 3)
    buf = io.BytesIO(df.to_csv(index=False).encode())
    st = client.post("/api/dataset/upload", files={"file": ("traffic.csv", buf, "text/csv")}).json()
    assert st["dataset"]["nRows"] == 800 and st["dataset"]["target"] == "label"
    bad = client.post("/api/dataset/prepare", json={"target": "flow_duration"})
    assert bad.status_code == 400 and "classes" in bad.json()["detail"]
    assert client.post("/api/dataset/prepare", json={"target": "label", "scaling": "minmax"}).status_code == 200
    assert client.post("/api/jobs", json={"kind": "train"}).status_code == 400  # no clients yet
    assert client.post("/api/clients", json={"numClients": 9}).status_code == 422
    assert client.post("/api/dataset/upload", files={"file": ("x.txt", b"a,b", "text/plain")}).status_code == 400


def test_detection_and_model_export():
    client.post("/api/quickstart")
    client.post("/api/jobs", json={"kind": "train", "train": FAST, "attack": {"malicious": [1]}})
    j = wait_job()
    assert j["status"] == "done"
    assert all("client_dist" in h for h in j["history"])
    info = client.get("/api/model").json()
    assert info["experimentId"] == j["resultId"]
    r = client.post("/api/detect/sample", json={"n": 30, "seed": 1}).json()
    assert r["summary"]["total"] == 30 and 0 <= r["summary"]["accuracy"] <= 1
    assert abs(sum(r["rows"][0]["probs"].values()) - 1) < 1e-4
    csv = backend.generate_sample(40, 5).to_csv(index=False).encode()
    r = client.post("/api/detect/upload", files={"file": ("flows.csv", io.BytesIO(csv), "text/csv")})
    assert r.status_code == 200 and r.json()["summary"]["total"] == 40
    bad = client.post("/api/detect/upload", files={"file": ("x.csv", io.BytesIO(b"a,b\n1,2\n"), "text/csv")})
    assert bad.status_code == 400 and "missing" in bad.json()["detail"]
    pt = client.get("/api/model/download")
    blob = torch.load(io.BytesIO(pt.content), weights_only=False)
    assert blob["class_names"] and "state_dict" in blob
