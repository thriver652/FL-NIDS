/**
 * Colour palettes for screen and for photocopy / print.
 *
 * Photocopiers and mono laser printers turn every colour into a gray, so blue and cyan become
 * the same gray. In print mode we therefore (1) use well-separated grays and (2) add a second
 * cue to every series: dashed lines with different markers, and hatched / dotted bar fills.
 *
 * `COLORS` is a shared object whose values are swapped by applyPalette(); components read
 * COLORS.x while rendering, so they pick up the right palette after a re-render.
 */
const SCREEN = {
  fedavg: '#3b82f6', median: '#22d3ee', centralized: '#a78bfa', local_ensemble: '#f59e0b',
  grid: '#1e2f5c', axis: '#8aa0c8', danger: '#f87171', ok: '#34d399',
};
const PRINT = {
  fedavg: '#111111', median: '#5c5c5c', centralized: '#8f8f8f', local_ensemble: '#c2c2c2',
  grid: '#b5b5b5', axis: '#222222', danger: '#111111', ok: '#333333',
};
export const COLORS = { ...SCREEN };
export function applyPalette(print) { Object.assign(COLORS, print ? PRINT : SCREEN); }

// "role" = visual identity of a series (s1..s4); model keys map onto roles.
export const ROLE = { fedavg: 's1', median: 's2', centralized: 's3', local_ensemble: 's4' };
const LINE_GRAY = { s1: '#111111', s2: '#4a4a4a', s3: '#777777', s4: '#9a9a9a' };
const DASH = { s1: undefined, s2: '8 4', s3: '2 4', s4: '10 3 2 3' };

function Marker({ cx, cy, role }) {
  if (cx == null || cy == null) return null;
  const f = '#ffffff', s = '#111111';
  if (role === 's1') return <circle cx={cx} cy={cy} r={4} fill={s} stroke={s} />;
  if (role === 's2') return <rect x={cx - 4} y={cy - 4} width={8} height={8} fill={f} stroke={s} strokeWidth={1.8} />;
  if (role === 's3') return <polygon points={`${cx},${cy - 5} ${cx - 5},${cy + 4} ${cx + 5},${cy + 4}`} fill={s} stroke={s} />;
  return <polygon points={`${cx},${cy - 5} ${cx + 5},${cy} ${cx},${cy + 5} ${cx - 5},${cy}`} fill={f} stroke={s} strokeWidth={1.8} />;
}

/** Props for a <Line>: coloured on screen, gray + dash pattern + marker in print mode. */
export function lineProps(role, print, color, screenDot = false) {
  if (!print) return { stroke: color, strokeWidth: 2.5, dot: screenDot, isAnimationActive: false };
  return {
    stroke: LINE_GRAY[role], strokeWidth: 2.5, strokeDasharray: DASH[role], isAnimationActive: false,
    dot: (p) => <Marker key={p.key ?? p.index} cx={p.cx} cy={p.cy} role={role} />,
  };
}

/** Props for a <Bar>: coloured on screen, hatched / dotted fill with an outline in print mode. */
export function barProps(role, print, color) {
  if (!print) return { fill: color, isAnimationActive: false };
  return { fill: `url(#pat-${role})`, stroke: '#111111', strokeWidth: 1, isAnimationActive: false };
}
export function classBarProps(i, print, color) {
  if (!print) return { fill: color, isAnimationActive: false };
  return { fill: `url(#pat-c${i % 8})`, stroke: '#111111', strokeWidth: 1, isAnimationActive: false };
}

const hatch = (id, dir, bg = '#ffffff', w = 7) => (
  <pattern key={id} id={id} width={w} height={w} patternUnits="userSpaceOnUse" patternTransform={`rotate(${dir})`}>
    <rect width={w} height={w} fill={bg} /><line x1="0" y1="0" x2="0" y2={w} stroke="#111111" strokeWidth="2.2" />
  </pattern>
);
const dots = (id, bg = '#ffffff') => (
  <pattern key={id} id={id} width="7" height="7" patternUnits="userSpaceOnUse">
    <rect width="7" height="7" fill={bg} /><circle cx="3.5" cy="3.5" r="1.4" fill="#111111" />
  </pattern>
);
const solid = (id, c) => <pattern key={id} id={id} width="4" height="4" patternUnits="userSpaceOnUse"><rect width="4" height="4" fill={c} /></pattern>;

/** Hidden SVG that holds every fill pattern; charts reference them with fill="url(#id)". */
export function PatternDefs() {
  return (
    <svg width="0" height="0" style={{ position: 'absolute' }} aria-hidden="true" focusable="false">
      <defs>
        {solid('pat-s1', '#111111')}
        {hatch('pat-s2', 45)}
        {dots('pat-s3')}
        {solid('pat-s4', '#d2d2d2')}
        {solid('pat-c0', '#111111')}
        {hatch('pat-c1', 45)}
        {dots('pat-c2')}
        {solid('pat-c3', '#8f8f8f')}
        {hatch('pat-c4', -45)}
        {dots('pat-c5', '#d2d2d2')}
        {solid('pat-c6', '#d2d2d2')}
        {hatch('pat-c7', 0)}
      </defs>
    </svg>
  );
}
