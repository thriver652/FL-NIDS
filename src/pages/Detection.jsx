import { useRef, useState } from 'react';
import { Bar, BarChart, CartesianGrid, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { useApp } from '../context/AppContext.jsx';
import { api } from '../lib/api.js';
import { downloadCsv, r4 } from '../lib/download.js';
import { barProps } from '../lib/palette.jsx';
import { Alert, Badge, Button, Card, COLORS, Empty, Field, LinkButton, NumberInput, PageHeader, Stat, Table, Td, pct, tooltipStyle } from '../components/ui.jsx';

/**
 * Live intrusion detection: the trained federated global model classifies network flows.
 * Flows come from the held-out test set or from an uploaded CSV with the same feature columns.
 */
export default function Detection() {
  const { modelInfo, print } = useApp();
  const [n, setN] = useState(25);
  const [res, setRes] = useState(null);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState(false);
  const [onlyAttacks, setOnlyAttacks] = useState(false);
  const fileRef = useRef(null);

  const run = (fn) => async () => {
    setError(''); setBusy(true);
    try { setRes(await fn()); } catch (e) { setError(e.message); } finally { setBusy(false); }
  };

  if (!modelInfo) {
    return (
      <>
        <PageHeader title="Live Intrusion Detection" />
        <Empty title="No trained model yet" action={<LinkButton to="/training" variant="primary">Train a federated model</LinkButton>}>
          After a federated training run, the global model is kept on the server and can classify new network flows here.
        </Empty>
      </>
    );
  }

  const s = res?.summary;
  const rows = res ? res.rows.filter((r) => !onlyAttacks || r.is_attack) : [];
  const counts = s ? Object.entries(s.counts).map(([cls, count]) => ({ cls, count })) : [];
  const benignCount = s ? s.total - s.flagged : 0;

  const exportRows = () => downloadCsv('fl_nids_detections.csv',
    ['flow', ...s.featureColumns, 'predicted', 'confidence', 'is_attack', 'actual', 'correct'],
    res.rows.map((r) => [r.id, ...s.featureColumns.map((c) => r.features[c]), r.predicted, r4(r.confidence), r.is_attack, r.actual ?? '', r.correct ?? '']));

  return (
    <>
      <PageHeader title="Live Intrusion Detection"
        subtitle="The trained federated global model classifies network flows. New data goes through the same preprocessing (imputation, one-hot encoding, scaling) that was fitted on the training split." />

      <div className="grid gap-6 lg:grid-cols-3">
        <Card title="Deployed model" subtitle="Most recent Federated Learning run" className="lg:col-span-1"
          right={<a href={api.modelDownloadUrl()} className="text-xs font-medium text-cyan hover:underline">Download .pt</a>}>
          <div className="space-y-2 text-sm text-slate-300">
            <div className="flex flex-wrap gap-1.5">
              <Badge tone="blue">{modelInfo.algorithm === 'median' ? 'Coordinate-wise Median' : 'FedAvg'}</Badge>
              <Badge tone={modelInfo.malicious.length ? 'red' : 'green'}>{modelInfo.malicious.length} malicious during training</Badge>
              {modelInfo.dropoutRate > 0 && <Badge tone="amber">{Math.round(modelInfo.dropoutRate * 100)}% dropout</Badge>}
            </div>
            <div>Test accuracy <b className="text-white">{pct(modelInfo.accuracy)}</b>, macro F1 <b className="text-white">{pct(modelInfo.f1_macro)}</b></div>
            <div className="text-xs text-slate-400">{modelInfo.dataset} - trained {new Date(modelInfo.trainedAt).toLocaleString()}</div>
            <div className="text-xs text-slate-400">Classes: {modelInfo.classNames.join(', ')}</div>
          </div>
        </Card>

        <Card title="Analyse traffic" className="lg:col-span-2">
          <div className="grid gap-5 md:grid-cols-2">
            <div className="space-y-3 rounded-lg bg-navy-900 p-4">
              <div className="text-sm font-medium text-white">Random flows from the test set</div>
              <Field label="Number of flows" hint="Held-out data that no client trained on; true labels are known.">
                <NumberInput value={n} min={1} max={200} step={5} onChange={setN} />
              </Field>
              <Button disabled={busy} onClick={run(() => {
                if (!(n >= 1 && n <= 200)) throw new Error('Number of flows must be between 1 and 200.');
                return api.detectSample(n);
              })}>{busy ? 'Analysing...' : 'Analyse flows'}</Button>
            </div>
            <div className="space-y-3 rounded-lg bg-navy-900 p-4">
              <div className="text-sm font-medium text-white">Upload flows (CSV)</div>
              <p className="text-xs text-slate-400">
                Needs the feature columns the model was trained on ({modelInfo.features.length}: {modelInfo.features.slice(0, 4).join(', ')}{modelInfo.features.length > 4 ? ', ...' : ''}).
                If a <code>{modelInfo.target}</code> column is present, accuracy is shown too. First 500 rows are analysed.
              </p>
              <input ref={fileRef} type="file" accept=".csv" className="hidden"
                onChange={(e) => { const f = e.target.files[0]; e.target.value = ''; if (f) run(() => api.detectUpload(f))(); }} />
              <Button variant="ghost" disabled={busy} onClick={() => fileRef.current.click()}>Choose CSV file</Button>
            </div>
          </div>
          {error && <Alert type="error" className="mt-4" title="Detection failed">{error}</Alert>}
        </Card>
      </div>

      {res && (
        <>
          <div className="mt-6 grid grid-cols-2 gap-4 lg:grid-cols-4">
            <Stat label="Flows analysed" value={s.total} hint={res.source} />
            <Stat label="Flagged as attack" value={s.flagged} hint={s.hasBenignClass ? `${pct(s.flagged / s.total, 1)} of flows` : 'No benign class in data'} accent="text-red-300" />
            <Stat label="Benign" value={s.hasBenignClass ? benignCount : '-'} accent="text-emerald-300" />
            <Stat label="Accuracy on these flows" value={s.accuracy != null ? pct(s.accuracy, 1) : '-'} hint={s.accuracy != null ? 'compared with true labels' : 'no labels in file'} accent="text-cyan" />
          </div>

          <div className="mt-6 space-y-6">
            <Card title="Predicted traffic classes" subtitle="Green = benign, red = attack classes">
              <div className="h-56">
                <ResponsiveContainer>
                  <BarChart data={counts} margin={{ top: 5, right: 10, left: 0, bottom: 5 }}>
                    <CartesianGrid stroke={COLORS.grid} strokeDasharray="3 3" vertical={false} />
                    <XAxis dataKey="cls" stroke={COLORS.axis} fontSize={11} interval={0} />
                    <YAxis stroke={COLORS.axis} fontSize={11} allowDecimals={false} />
                    <Tooltip {...tooltipStyle} />
                    <Bar dataKey="count" name="Flows" {...barProps('s1', print, '#3b82f6')} radius={[4, 4, 0, 0]}>
                      {!print && counts.map((c) => <Cell key={c.cls} fill={/^(benign|normal)/i.test(c.cls) ? '#34d399' : '#f87171'} />)}
                    </Bar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
            </Card>

            <Card title="Flow verdicts" right={
              <div className="flex items-center gap-3">
                <label className="flex items-center gap-1.5 text-xs text-slate-300">
                  <input type="checkbox" checked={onlyAttacks} onChange={(e) => setOnlyAttacks(e.target.checked)} /> Only attacks
                </label>
                <Button variant="ghost" onClick={exportRows}>Export CSV</Button>
              </div>}>
              <div className="max-h-96 overflow-y-auto">
                <Table head={['#', ...s.featureColumns, 'Verdict', 'Confidence', ...(s.accuracy != null ? ['Actual', ''] : [])]}>
                  {rows.map((r) => (
                    <tr key={r.id} className={r.correct === false ? 'bg-amber-500/5' : ''}>
                      <Td className="text-slate-500">{r.id}</Td>
                      {s.featureColumns.map((c) => <Td key={c} className="text-slate-400">{r.features[c] ?? 'NaN'}</Td>)}
                      <Td><Badge tone={r.is_attack ? 'red' : 'green'}>{r.predicted}</Badge></Td>
                      <Td title={Object.entries(r.probs).map(([k, v]) => `${k}: ${pct(v, 1)}`).join('\n')}>
                        <div className="flex items-center gap-2">
                          <div className="h-1.5 w-16 rounded bg-navy-700"><div className="h-1.5 rounded bg-cyan" style={{ width: `${r.confidence * 100}%` }} /></div>
                          <span className="text-xs">{pct(r.confidence, 0)}</span>
                        </div>
                      </Td>
                      {s.accuracy != null && <><Td className="text-slate-300">{r.actual}</Td><Td className={r.correct ? 'text-emerald-300' : 'text-amber-300'}>{r.correct ? 'correct' : 'wrong'}</Td></>}
                    </tr>
                  ))}
                </Table>
                {rows.length === 0 && <p className="py-6 text-center text-sm text-slate-400">No flows match the filter.</p>}
              </div>
              <p className="mt-3 text-xs text-slate-400">Hover a confidence bar to see the probability of every class (softmax output of the MLP).</p>
            </Card>
          </div>
        </>
      )}
    </>
  );
}
