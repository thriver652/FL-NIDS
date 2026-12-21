# FL-NIDS: one container that serves the React UI and the FastAPI backend.
# Works on Render (render.yaml), Railway, Cloud Run, Hugging Face or any Docker host ($PORT is respected).

# ---------- 1. build the React frontend ----------
FROM node:22-slim AS frontend
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY index.html vite.config.js ./
COPY public ./public
COPY src ./src
RUN npm run build

# ---------- 2. Python backend + built UI ----------
FROM python:3.12-slim
# One PyTorch thread: on small cloud CPUs (e.g. 0.1 vCPU) extra threads only compete and training gets ~2x slower.
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    PORT=7860 FLNIDS_DB=/app/data/experiments.db
# run as a non-root user
RUN useradd -m -u 1000 user
WORKDIR /app
COPY backend/requirements-deploy.txt ./backend/
# CPU-only PyTorch keeps the image small (no CUDA libraries needed for this MLP)
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch \
 && pip install -r backend/requirements-deploy.txt
COPY backend ./backend
COPY --from=frontend /app/dist ./dist
RUN mkdir -p /app/data && chown -R user:user /app
USER user
WORKDIR /app/backend
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s CMD python -c "import urllib.request,os;urllib.request.urlopen(f'http://localhost:{os.environ.get(\"PORT\",\"7860\")}/api/health')"
CMD ["sh", "-c", "uvicorn app:app --host 0.0.0.0 --port ${PORT}"]
