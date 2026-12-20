"""
Background jobs. Training runs in a thread so the API stays responsive;
the frontend polls GET /api/jobs/current for progress (round-by-round loss and accuracy).

job kinds:  train   - one federated run (FedAvg or Median)
            compare - centralized + local ensemble + FedAvg + Median under the same settings
            sweep   - FedAvg vs Median while varying #malicious clients or the dropout rate
"""
import threading
import traceback
import uuid

from .federated import Cancelled, build_clients, run_centralized, run_federated, run_local_ensemble


def _env(data, parts, attack, train):
    return {
        "clients": build_clients(data, parts, attack, int(train["seed"])),
        "test": {"X": data["Xte"], "y": data["yte"]},
        "d": data["d"],
        "class_names": data["classNames"],
    }


def task_train(data, parts, attack, train, report, stop, **_):
    env = _env(data, parts, attack, train)
    res = run_federated(**env, algorithm=train["algorithm"], cfg=train, attack=attack, should_stop=stop,
                        on_round=lambda rec: report(rec["round"] / train["rounds"],
                                                    f"Round {rec['round']}/{train['rounds']}", rec))
    return {"kind": "train", **res}


def task_compare(data, parts, attack, train, report, stop, **_):
    env = _env(data, parts, attack, train)
    R = train["rounds"]
    stage = lambda i, frac, msg, rec=None: report((i + frac) / 4, msg, rec, i)  # noqa: E731

    centralized = run_centralized(data, env["test"], train, should_stop=stop,
                                  on_epoch=lambda e, n: stage(0, e / n, f"Centralized MLP: epoch {e}/{n}"))
    local = run_local_ensemble(**env, cfg=train, should_stop=stop,
                               on_client=lambda k, n: stage(1, k / n, f"Local models: client {k}/{n}"))
    fedavg = run_federated(**env, algorithm="fedavg", cfg=train, attack=attack, should_stop=stop,
                           on_round=lambda rec: stage(2, rec["round"] / R, f"FedAvg: round {rec['round']}/{R}", rec))
    median = run_federated(**env, algorithm="median", cfg=train, attack=attack, should_stop=stop,
                           on_round=lambda rec: stage(3, rec["round"] / R, f"Median: round {rec['round']}/{R}", rec))
    return {"kind": "compare", "models": {"centralized": centralized, "local_ensemble": local,
                                          "fedavg": fedavg, "median": median}}


def task_sweep(data, parts, attack, train, report, stop, sweep, **_):
    param, values = sweep["param"], sweep["values"]
    points = {"fedavg": [], "median": []}
    total, done = len(values) * 2, 0
    for value in values:
        atk = dict(attack)
        if param == "malicious":
            atk["malicious"] = list(range(int(value)))
        else:
            atk["dropoutRate"] = float(value)
        env = _env(data, parts, atk, train)
        for algorithm in ("fedavg", "median"):
            m = run_federated(**env, algorithm=algorithm, cfg=train, attack=atk, should_stop=stop)["metrics"]
            points[algorithm].append({"value": value, "accuracy": m["accuracy"], "f1_macro": m["f1_macro"],
                                      "recall_macro": m["recall_macro"], "fpr_macro": m["fpr_macro"]})
            done += 1
            name = "Malicious clients" if param == "malicious" else "Dropout"
            report(done / total, f"{name} = {value} - {'FedAvg' if algorithm == 'fedavg' else 'Median'} done ({done}/{total})")
    return {"kind": "sweep", "param": param, "values": values, "points": points}


TASKS = {"train": task_train, "compare": task_compare, "sweep": task_sweep}


class JobManager:
    """Runs one job at a time and keeps its live state for polling."""

    def __init__(self):
        self.lock = threading.Lock()
        self.state = {"status": "idle"}
        self._stop = threading.Event()
        self._thread = None

    def running(self):
        return self.state.get("status") == "running"

    def snapshot(self):
        with self.lock:
            return {**self.state, "history": list(self.state.get("history", []))}

    def start(self, kind, label, on_done, **kwargs):
        if self.running():
            raise RuntimeError("Another job is already running.")
        self._stop = threading.Event()
        stop_event = self._stop
        job_id = uuid.uuid4().hex[:8]
        with self.lock:
            self.state = {"id": job_id, "status": "running", "kind": kind, "label": label, "progress": 0.0,
                          "message": "Starting...", "history": [], "stage": 0, "error": None, "resultId": None}

        def report(frac, message, rec=None, stage=None):
            with self.lock:
                if stop_event.is_set():
                    return
                self.state["progress"], self.state["message"] = frac, message
                if stage is not None:
                    self.state["stage"] = stage
                if rec is not None:
                    self.state["history"].append({**rec, "stage": stage or 0})

        def finish(**changes):  # ignore a stopped job that ends after a newer job has started
            with self.lock:
                if self.state.get("id") == job_id:
                    self.state.update(**changes)

        def run():
            try:
                result = TASKS[kind](report=report, stop=stop_event.is_set, **kwargs)
                if stop_event.is_set():
                    raise Cancelled()
                finish(status="done", progress=1.0, message="Completed", resultId=on_done(result))
            except Cancelled:
                finish(status="cancelled", message="Stopped by user")
            except Exception as exc:  # noqa: BLE001 - shown in the UI
                traceback.print_exc()
                finish(status="error", error=str(exc) or exc.__class__.__name__)

        self._thread = threading.Thread(target=run, daemon=True)
        self._thread.start()

    def cancel(self):
        if self.running():
            self._stop.set()
            with self.lock:
                self.state.update(status="cancelled", message="Stopped by user")
