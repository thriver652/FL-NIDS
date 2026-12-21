// Small fetch wrapper for the FastAPI backend. In development Vite proxies /api to http://localhost:8000.
const BASE = import.meta.env.VITE_API_URL || '';

async function request(method, path, body) {
  const opts = { method, headers: {} };
  if (body instanceof FormData) opts.body = body;
  else if (body !== undefined) { opts.headers['Content-Type'] = 'application/json'; opts.body = JSON.stringify(body); }
  let res;
  try {
    res = await fetch(`${BASE}/api${path}`, opts);
  } catch {
    throw new Error('Cannot reach the backend. Start it with: cd backend && uvicorn app:app --reload --port 8000');
  }
  const text = await res.text();
  let data = null;
  try { data = text ? JSON.parse(text) : null; } catch { /* not JSON */ }
  if (!res.ok) {
    const d = data?.detail;
    // FastAPI validation errors come as a list of { loc, msg }
    const msg = Array.isArray(d) ? d.map((e) => `${e.loc?.slice(-1)[0] ?? 'value'}: ${e.msg}`).join('; ') : d;
    throw new Error(msg || `Request failed (${res.status})`);
  }
  return data;
}

export const api = {
  health: () => request('GET', '/health'),
  state: () => request('GET', '/state'),
  sample: (rows) => request('POST', '/dataset/sample', { rows }),
  upload: (file) => { const f = new FormData(); f.append('file', file); return request('POST', '/dataset/upload', f); },
  setTarget: (target) => request('POST', '/dataset/target', { target }),
  prepare: (opts) => request('POST', '/dataset/prepare', opts),
  clients: (cfg) => request('POST', '/clients', cfg),
  quickstart: () => request('POST', '/quickstart'),
  startJob: (body) => request('POST', '/jobs', body),
  job: () => request('GET', '/jobs/current'),
  cancelJob: () => request('POST', '/jobs/cancel'),
  experiments: () => request('GET', '/experiments'),
  deleteExperiment: (id) => request('DELETE', `/experiments/${id}`),
  clearExperiments: () => request('DELETE', '/experiments'),
  model: () => request('GET', '/model'),
  detectSample: (n, seed) => request('POST', '/detect/sample', { n, seed }),
  detectUpload: (file) => { const f = new FormData(); f.append('file', file); return request('POST', '/detect/upload', f); },
  modelDownloadUrl: () => `${BASE}/api/model/download`,
  sampleCsvUrl: (rows = 6000) => `${BASE}/api/dataset/sample.csv?rows=${rows}`,
};
