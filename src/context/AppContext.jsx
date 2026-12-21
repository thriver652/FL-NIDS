import { createContext, useCallback, useContext, useEffect, useRef, useState } from 'react';
import { api } from '../lib/api.js';
import { applyPalette } from '../lib/palette.jsx';

/**
 * Global app state. The Python backend owns the data and does all training;
 * this context mirrors the backend session and polls running jobs for progress.
 */
const Ctx = createContext(null);
export const useApp = () => useContext(Ctx);

const load = (key, fallback) => {
  try { return { ...fallback, ...JSON.parse(localStorage.getItem(key) || '{}') }; } catch { return fallback; }
};
const save = (key, value) => { try { localStorage.setItem(key, JSON.stringify(value)); } catch { /* storage blocked */ } };

export const DEFAULT_CLIENTS = { numClients: 5, distribution: 'iid', alpha: 0.3, seed: 42 };
export const DEFAULT_TRAIN = { algorithm: 'fedavg', rounds: 10, localEpochs: 2, lr: 0.05, batchSize: 64, hidden: '64,32', seed: 42, clipNorm: 0, noiseStd: 0 };
export const DEFAULT_ATTACK = { malicious: [], flipFraction: 1, flipMode: 'shift', dropoutRate: 0 };
const IDLE = { status: 'idle', kind: null, label: '', progress: 0, message: '', history: [], error: null, stage: 0 };

export function AppProvider({ children }) {
  const [table, setTable] = useState(null);        // { name, nRows, columns, preview, stats }
  const [target, setTargetState] = useState('');
  const [prepared, setPrepared] = useState(null);  // { summary }
  const [partition, setPartition] = useState(null); // { parts (sizes), matrix, cfg }
  const [clientCfg, setClientCfg] = useState(() => load('fl.clients', DEFAULT_CLIENTS));
  const [trainCfg, setTrainCfg] = useState(() => load('fl.train', DEFAULT_TRAIN));
  const [attackCfg, setAttackCfg] = useState(() => load('fl.attack', DEFAULT_ATTACK));
  const [experiments, setExperiments] = useState([]);
  const [job, setJob] = useState(IDLE);
  const [modelInfo, setModelInfo] = useState(null); // latest trained global model (Live Detection)
  const [backend, setBackend] = useState({ status: 'checking', error: null });
  const [print, setPrint] = useState(() => localStorage.getItem('fl.print') === '1'); // photocopy-friendly mode
  const poll = useRef(null);

  applyPalette(print);
  useEffect(() => {
    document.documentElement.dataset.theme = print ? 'print' : 'dark';
    try { localStorage.setItem('fl.print', print ? '1' : '0'); } catch { /* ignore */ }
  }, [print]);
  useEffect(() => save('fl.clients', clientCfg), [clientCfg]);
  useEffect(() => save('fl.train', trainCfg), [trainCfg]);
  useEffect(() => save('fl.attack', attackCfg), [attackCfg]);

  /** Copies the backend session ({ dataset, prepared, partition }) into React state. */
  const applyState = useCallback((s) => {
    setTable(s.dataset);
    setTargetState(s.dataset?.target || '');
    setPrepared(s.prepared ? { summary: s.prepared } : null);
    if (s.partition) {
      setPartition({ parts: s.partition.sizes, matrix: s.partition.matrix, cfg: s.partition.cfg });
      setClientCfg(s.partition.cfg);
      const K = s.partition.sizes.length;
      setAttackCfg((a) => ({ ...a, malicious: a.malicious.filter((k) => k < K) }));
    } else {
      setPartition(null);
      setAttackCfg((a) => ({ ...a, malicious: [] }));
    }
  }, []);

  const refreshExperiments = useCallback(() => api.experiments().then(setExperiments), []);

  // ---------------- job polling ----------------
  const stopPolling = () => { clearInterval(poll.current); poll.current = null; };
  const startPolling = useCallback(() => {
    stopPolling();
    poll.current = setInterval(async () => {
      try {
        const j = await api.job();
        setJob({ ...IDLE, ...j });
        if (j.status !== 'running') {
          stopPolling();
          if (j.status === 'done') { refreshExperiments(); if (j.kind === 'train') api.model().then(setModelInfo).catch(() => {}); }
        }
      } catch (e) {
        stopPolling();
        setJob((prev) => ({ ...prev, status: 'error', error: e.message }));
      }
    }, 400);
  }, [refreshExperiments]);
  useEffect(() => stopPolling, []);

  // ---------------- initial load: reconnect to the backend session ----------------
  const connect = useCallback(async () => {
    setBackend({ status: 'checking', error: null });
    try {
      await api.health();
      const [s, exps, j, mi] = await Promise.all([api.state(), api.experiments(), api.job(), api.model()]);
      applyState(s); setExperiments(exps); setModelInfo(mi);
      if (j.status === 'running') { setJob({ ...IDLE, ...j }); startPolling(); }
      setBackend({ status: 'online', error: null });
    } catch (e) {
      setBackend({ status: 'offline', error: e.message });
    }
  }, [applyState, startPolling]);
  useEffect(() => { connect(); }, [connect]);

  // ---------------- dataset ----------------
  const loadSample = useCallback(async (rows = 6000) => applyState(await api.sample(rows)), [applyState]);

  const loadFile = useCallback(async (file) => {
    if (!file) throw new Error('No file selected.');
    if (!/\.csv$/i.test(file.name)) throw new Error('Please upload a .csv file.');
    if (file.size > 100 * 1024 * 1024) throw new Error('File is larger than 100 MB. Please upload a smaller sample of the dataset.');
    applyState(await api.upload(file));
  }, [applyState]);

  /** Changing the label column recomputes the class distribution on the server. */
  const setTarget = useCallback(async (t) => {
    setTargetState(t);
    try {
      const r = await api.setTarget(t);
      setTable((tb) => (tb ? { ...tb, target: r.target, stats: r.stats } : tb));
    } catch { /* keep old stats; error shows on prepare */ }
  }, []);

  const prepare = useCallback(async (opts) => {
    const s = await api.prepare({ ...opts, target });
    applyState(s);
    return s.prepared;
  }, [target, applyState]);

  const configureClients = useCallback(async (cfg) => {
    if (!prepared) throw new Error('Prepare the dataset first (Dataset page).');
    applyState(await api.clients(cfg));
  }, [prepared, applyState]);

  const quickStart = useCallback(async () => applyState(await api.quickstart()), [applyState]);

  // ---------------- jobs (training / comparison / sweep) ----------------
  const validate = (train, attack) => {
    if (backend.status !== 'online') return 'The backend is not running. Start it and press Retry.';
    if (!prepared) return 'Prepare a dataset first (Dataset page).';
    if (!partition) return 'Create the federated clients first (Clients page).';
    if (!(train.rounds >= 1 && train.rounds <= 100)) return 'Rounds must be between 1 and 100.';
    if (!(train.localEpochs >= 1 && train.localEpochs <= 20)) return 'Local epochs must be between 1 and 20.';
    if (!(train.lr > 0 && train.lr <= 1)) return 'Learning rate must be in (0, 1].';
    if (!(train.batchSize >= 8 && train.batchSize <= 512)) return 'Batch size must be between 8 and 512.';
    if (train.clipNorm < 0 || train.noiseStd < 0) return 'Clipping norm and noise std cannot be negative.';
    if (attack.dropoutRate < 0 || attack.dropoutRate > 0.9) return 'Dropout rate must be between 0 and 0.9.';
    return null;
  };

  const startJob = useCallback((kind, label, extra = {}) => {
    if (job.status === 'running') return { ok: false, error: 'Another job is already running.' };
    const err = validate(trainCfg, attackCfg);
    if (err) { setJob({ ...IDLE, status: 'error', kind, label, error: err }); return { ok: false, error: err }; }
    setJob({ ...IDLE, status: 'running', kind, label, message: 'Starting...' });
    api.startJob({ kind, label, train: trainCfg, attack: attackCfg, ...extra })
      .then((j) => { setJob({ ...IDLE, ...j }); startPolling(); })
      .catch((e) => setJob({ ...IDLE, status: 'error', kind, label, error: e.message }));
    return { ok: true };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [job.status, prepared, partition, trainCfg, attackCfg, backend.status, startPolling]);

  const startTrain = useCallback(() => startJob('train', trainCfg.algorithm === 'median' ? 'Federated MLP (Median)' : 'Federated MLP (FedAvg)'), [startJob, trainCfg.algorithm]);
  const startCompare = useCallback(() => startJob('compare', 'Model comparison'), [startJob]);
  const startSweep = useCallback((param) => {
    const K = partition?.parts.length || 0;
    const values = param === 'malicious' ? Array.from({ length: K }, (_, i) => i) : [0, 0.2, 0.4, 0.6, 0.8];
    return startJob('sweep', param === 'malicious' ? 'Attack study: malicious clients' : 'Attack study: client dropout', { sweep: { param, values } });
  }, [startJob, partition]);

  const cancelJob = useCallback(async () => {
    stopPolling();
    setJob((j) => ({ ...j, status: 'cancelled', message: 'Stopped by user' }));
    try { await api.cancelJob(); } catch { /* backend gone: nothing to stop */ }
  }, []);

  const clearExperiments = useCallback(async () => { await api.clearExperiments(); setExperiments([]); }, []);
  const deleteExperiment = useCallback(async (id) => { await api.deleteExperiment(id); setExperiments((p) => p.filter((e) => e.id !== id)); }, []);

  const value = {
    table, datasetName: table?.name || '', target, setTarget, prepared, partition,
    clientCfg, trainCfg, setTrainCfg, attackCfg, setAttackCfg,
    experiments, job, setJob, modelInfo, print, setPrint, backend, connect,
    loadSample, loadFile, prepare, configureClients,
    startTrain, startCompare, startSweep, cancelJob, clearExperiments, deleteExperiment, quickStart,
  };
  return <Ctx.Provider value={value}>{children}</Ctx.Provider>;
}
