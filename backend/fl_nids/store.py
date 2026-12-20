"""Experiment history in SQLite (one row per finished run)."""
import json
import sqlite3
import threading

KEEP = 50  # newest experiments kept


class ExperimentStore:
    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()
        with self._conn() as c:
            c.execute("""CREATE TABLE IF NOT EXISTS experiments (
                id TEXT PRIMARY KEY, created_at TEXT, kind TEXT, label TEXT,
                dataset TEXT, config TEXT, result TEXT)""")

    def _conn(self):
        return sqlite3.connect(self.path)

    def add(self, exp):
        with self.lock, self._conn() as c:
            c.execute("INSERT INTO experiments VALUES (?,?,?,?,?,?,?)",
                      (exp["id"], exp["createdAt"], exp["kind"], exp["label"], exp["dataset"],
                       json.dumps(exp["config"]), json.dumps(exp["result"])))
            c.execute("DELETE FROM experiments WHERE id NOT IN "
                      "(SELECT id FROM experiments ORDER BY created_at DESC LIMIT ?)", (KEEP,))

    def list(self):
        with self.lock, self._conn() as c:
            rows = c.execute("SELECT id, created_at, kind, label, dataset, config, result "
                             "FROM experiments ORDER BY created_at DESC").fetchall()
        return [{"id": r[0], "createdAt": r[1], "kind": r[2], "label": r[3], "dataset": r[4],
                 "config": json.loads(r[5]), "result": json.loads(r[6])} for r in rows]

    def delete(self, exp_id=None):
        with self.lock, self._conn() as c:
            if exp_id is None:
                c.execute("DELETE FROM experiments")
            else:
                c.execute("DELETE FROM experiments WHERE id = ?", (exp_id,))
