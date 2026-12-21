# FL-NIDS: Federated Learning-Based Network Intrusion Detection with Robust Model Aggregation

B.Tech project: a working web application that demonstrates federated training of an MLP intrusion
detector with **FedAvg** and robust **coordinate-wise median** aggregation, under IID / non-IID data,
**label-flipping attacks** and **client dropout**.

| Layer | Technology |
|---|---|
| Frontend | React 19, Vite, Tailwind CSS 4, Recharts |
| Backend | Python, FastAPI |
| Machine learning | PyTorch (MLP), scikit-learn (preprocessing + metrics), NumPy, Pandas |
| Storage | SQLite (experiment history, `backend/experiments.db`) |

Every number on screen comes from real training on the backend. No metrics are hardcoded.

## Architecture

```
React UI (Vite, port 5173)  --/api-->  FastAPI (port 8000)
                                         |- fl_nids/data.py       load CSV, statistics, preprocessing
                                         |- fl_nids/partition.py  IID / non-IID (Dirichlet) split
                                         |- fl_nids/model.py      PyTorch MLP, LocalTrain (SGD)
                                         |- fl_nids/federated.py  FedAvg, Median, label flipping, dropout, baselines
                                         |- fl_nids/metrics.py    accuracy, macro P/R/F1, FPR, confusion matrix
                                         |- fl_nids/detect.py     live detection with the trained global model
                                         |- fl_nids/jobs.py       background training thread + progress
                                         '- fl_nids/store.py      SQLite experiment history
```

Training runs in a background thread; the UI polls `/api/jobs/current` and draws loss and accuracy round by round.

## Setup (Windows, first time)

Requires **Python 3.10+** (Anaconda is fine) and **Node.js 18+**.

```bat
cd backend
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
cd ..
npm install
```

(With Anaconda you can skip the venv and run `pip install -r backend\requirements.txt` in the Anaconda Prompt.)

## Run

**Option A - double-click `start.bat`** (opens the backend and frontend in two windows), then open http://localhost:5173.

**Option B - two terminals:**

```bat
:: terminal 1 - backend
cd backend
.venv\Scripts\activate
uvicorn app:app --reload --port 8000

:: terminal 2 - frontend
npm run dev
```

Open http://localhost:5173. API docs (Swagger): http://localhost:8000/docs.

**Single server for the demo:** `npm run build`, then start only the backend; it also serves the built UI at http://localhost:8000.

## Deploy (public website)

The app ships as **one Docker container** (`Dockerfile`): the React UI is built and served by the FastAPI backend.
It runs on any Docker host; the default target is a free **Hugging Face Space**, deployed automatically by GitHub Actions.

**One-time setup**

1. Create a free account at https://huggingface.co and make an access token with **Write** permission
   (Settings -> Access Tokens -> New token).
2. In this GitHub repo: Settings -> Secrets and variables -> Actions -> **New repository secret**,
   name `HF_TOKEN`, value = the token.
3. Push to `main` (or Actions -> *Test and deploy* -> *Run workflow*).

Every push to `main` then runs the tests and the frontend build, and, if they pass, deploys to
`https://huggingface.co/spaces/<hf-username>/fl-nids`. The live link is `https://<hf-username>-fl-nids.hf.space`
(also printed in the workflow summary). The first Docker build on Hugging Face takes about 5 minutes.
To use another Space name, add a repository **variable** `HF_SPACE` = `<hf-username>/<name>`.

Notes: a free Space sleeps after 48 hours without visitors and wakes up on the next visit (about a minute).
The demo keeps one shared session, so everyone who opens the link sees the same dataset and experiments.

Other hosts: `docker build -t fl-nids . && docker run -p 7860:7860 fl-nids` works locally, and the same image
runs on Render, Railway or Google Cloud Run (the `PORT` environment variable is respected).

## Tests

```bat
cd backend
pytest -q
```

Covers the aggregation rules, label flipping, partitioning, the full quick-start -> train -> compare -> sweep flow, CSV upload, live detection, model export and error handling.

## Demo script (about 3 minutes)

1. **Dashboard** -> *Quick start demo* (synthetic traffic, preprocessing, 5 IID clients).
2. **Federated Learning** -> pick FedAvg or Median, *Start federated training*; watch loss/accuracy per round.
3. **Clients** -> switch to *Non-IID*, *Re-create clients*, view the skewed class distribution.
4. **Attack Simulation** -> mark Client 1 malicious (label flipping), run *Vary number of malicious clients* or the dropout study.
5. **Model Comparison** -> *Run comparison*: Centralized vs Local Ensemble vs FedAvg vs Median.
6. **Evaluation** -> accuracy, macro precision/recall/F1, false-positive rate, confusion matrix, client divergence, communication payload. *Export CSV* for the report.
7. **Live Detection** -> *Analyse flows* classifies unseen test traffic with the trained global model (verdict + confidence),
   or upload a CSV of flows. *Download .pt* saves the trained model.

Tip for the viva: mark one client malicious and train with FedAvg. The **Client update divergence** chart shows that client's
update far from the others every round. Train again with Median and accuracy recovers, because the median ignores that outlier.

Typical result on the synthetic data (5 IID clients, 10 rounds): all four models reach about 89-90% accuracy with no attack.
With one label-flipping client, FedAvg drops to about 75% while Median stays near 89%.
On non-IID data Median is weaker than FedAvg, because honest client updates differ a lot. This is the trade-off the paper discusses.

## Where things are

| Paper concept | File |
|---|---|
| MLP (PyTorch), LocalTrain (mini-batch SGD with momentum) | `backend/fl_nids/model.py` |
| FedAvg, coordinate-wise median, dropout schedule, label flipping, clipping/noise | `backend/fl_nids/federated.py` |
| Centralized and local-ensemble baselines | `backend/fl_nids/federated.py` (`run_centralized`, `run_local_ensemble`) |
| IID / non-IID (Dirichlet) partitioning | `backend/fl_nids/partition.py` |
| Missing values, one-hot encoding, normalisation, stratified split | `backend/fl_nids/data.py` |
| Accuracy, macro P/R/F1, FPR, confusion matrix | `backend/fl_nids/metrics.py` |
| Client update divergence (L2 distance to the aggregated model) | `backend/fl_nids/federated.py` (`client_dist`) |
| Live detection, model export | `backend/fl_nids/detect.py`, `src/pages/Detection.jsx` |
| REST API | `backend/app.py` |
| Frontend API client / state | `src/lib/api.js`, `src/context/AppContext.jsx` |
| Pages | `src/pages/*` |

## Notes for the viva

- **FedAvg**: `w = sum_k (n_k / N) w_k`. **Median**: `w[j] = median_k w_k[j]` for every parameter j (`torch.quantile(..., 0.5)`).
- A model update is the flat parameter vector (`parameters_to_vector`), so both aggregators work on vectors.
- The test set is held out by the server. Imputers, encoders and scalers are fitted on the training split only (scikit-learn `ColumnTransformer`).
- The centralized MLP uses clean pooled data (upper-bound benchmark, needs data sharing). The local ensemble averages the softmax outputs of independently trained client models.
- Same seed => same data split, initial model and dropout schedule for every method, so comparisons are fair.
- Update clipping and Gaussian noise (Federated Learning page, advanced) are implementation-level protections, not a formal differential-privacy guarantee.
- The default dataset is synthetic (5 classes: Benign, DoS, PortScan, BruteForce, Botnet, with missing values and categorical columns). To use CIC-IDS2017, upload a sampled CSV (up to 100 MB) on the Dataset page and choose the label column.

## Print / photocopy mode

Toggle **Print mode** at the bottom of the sidebar for a white page with grayscale, pattern-coded charts.
Then press `Ctrl+P` and tick **Background graphics**.
