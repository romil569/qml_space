import { useApi, type Results as R, type Round, type Scored } from '../api'
import { MODEL_COLOR, Shell, Status } from './Bits'
const COLS = [['recall', 'Recall'], ['precision', 'Precision'], ['f2', 'F2'], ['pr_auc', 'PR-AUC']] as const

export function Results({ onClose }: { onClose?: () => void }) {
  const { data: d, error, retry } = useApi<R>('/api/results')
  return (
    <Shell title="Model results" sub={d && `Checked once on ${d.unused.events.toLocaleString('en-US')} real events no model had used, ${d.unused.high_risk} of them high risk`} onClose={onClose} size="wide">
      {!d ? <Status error={error} retry={retry} what="results" /> : <Body d={d} />}
    </Shell>
  )
}
function Body({ d }: { d: R }) {
  const u = d.unused, t = d.training, of = (r: Round, k: string) => r.models.find((m) => m.key === k)!, self = u.quantum_minus.quantum_old, rule = u.quantum_minus.rule
  const better = self.low > 0 ? 'The quantum model improved' : 'The quantum model did not clearly improve'
  const against = rule.high < 0 ? 'the simple rule is still clearly better' : rule.low > 0 ? 'it beats the simple rule' : 'its gap to the simple rule is within noise'
  return <>
    <p className="lead">{better}, {self.low > 0 && rule.low <= 0 ? 'but' : 'and'} {against}.</p>
    <p>On average it now catches {one(of(u, 'quantum').counts.caught)} of {u.high_risk} risky events, up from {one(of(u, 'quantum_old').counts.caught)}. The rule catches {one(of(u, 'rule').counts.caught)} by assuming the latest risk won't change. Use the rule as the main alert and treat the quantum model as an experiment.</p>
    <Table rows={u.models} head={['Caught', 'Missed', 'False alarms', 'Recall', 'Precision', 'F2']} cells={(m) => [
      [one(m.counts.caught)], [one(m.counts.missed)], [one(m.counts.false_alarms)], ...(['recall', 'precision'] as const).map((k) => [m.metrics[k].mean.toFixed(3), sd(m, k)]), [m.metrics.f2.mean.toFixed(3), `${m.f2_interval[0].toFixed(2)} – ${m.f2_interval[1].toFixed(2)}`]]} />
    <p className="note">Trained models show the average of {u.runs} runs, and ± is how much the runs varied. The range under F2 is the 95% interval from resampling the events. Quantum minus rule on F2 is {gap(rule)}. Quantum now minus before is {gap(self)}.</p>
    <p className="note">These events are ESA training events that were left out at first, because their last warning came 1 to 2 days before the approach. Their true outcome is less certain, and {u.high_risk} risky events is a small number.</p>
    <h3>On the training events</h3>
    <p>Each score comes from events held back from that model ({t.events.toLocaleString('en-US')} events, {t.high_risk} high risk, {t.runs} new runs). Here the quantum model and the rule are {t.quantum_minus.rule.low <= 0 && t.quantum_minus.rule.high >= 0 ? 'level within noise' : 'clearly apart'}: quantum minus rule on F2 is {gap(t.quantum_minus.rule)}. Quantum now minus before is {gap(t.quantum_minus.quantum_old)}.</p>
    <Table rows={t.models} head={COLS.map((c) => c[1])} cells={(m) => COLS.map(([k]) => [m.metrics[k].mean.toFixed(3), sd(m, k)])} />
    <h3>How to read these</h3>
    <dl className="terms">
      <dt>Recall</dt><dd>The share of truly risky events it caught.</dd>
      <dt>Precision</dt><dd>The share of its alerts that were truly risky.</dd>
      <dt>F2</dt><dd>One number for both, where a missed event costs more than a false alarm. This was the main score.</dd>
      <dt>PR-AUC</dt><dd>How well a method ranks risky events above safe ones, before any alert threshold.</dd>
    </dl>
    <details><summary>First-round test results</summary>
      <p className="note">From {d.first_round.events.toLocaleString('en-US')} test events, {d.first_round.high_risk} high risk, opened once before the improvements. They stay as they were, and the improved models have no scores here because those would not be clean.</p>
      <Table rows={d.first_round.models} head={COLS.map((c) => c[1])} cells={(m) => COLS.map(([k]) => [m.metrics[k].mean.toFixed(3), sd(m, k)])} />
    </details>
  </>
}
type Row = { key: string; name: string; role?: string; metrics: Scored['metrics'] }
function Table<T extends Row>({ rows, head, cells }: { rows: T[]; head: readonly string[]; cells: (m: T) => string[][] }) {
  return (
    <div className="scroll">
      <table className="results">
        <thead><tr><th scope="col">Method</th>{head.map((h) => <th key={h} scope="col">{h}</th>)}</tr></thead>
        <tbody>{rows.map((m) => (
          <tr key={m.key} className={m.key === 'rule' ? 'main' : ''} style={{ '--c': MODEL_COLOR[m.key] } as React.CSSProperties}>
            <th scope="row"><b>{m.name}</b>{m.role && <span>{m.role}</span>}</th>
            {cells(m).map(([v, s], i) => <td key={i}><b>{v}</b>{s && <span>{s}</span>}</td>)}
          </tr>
        ))}</tbody>
      </table>
    </div>
  )
}
const one = (v: number) => (Number.isInteger(v) ? String(v) : v.toFixed(1))
const sd = (m: Row, k: keyof Row['metrics']) => (m.metrics[k].sd > 0 && m.key !== 'rule' ? `± ${m.metrics[k].sd.toFixed(3)}` : 'Fixed rule')
const sign = (v: number) => (v < 0 ? '−' : '+') + Math.abs(v).toFixed(2)
const gap = (g: { gain: number; low: number; high: number }) => `${sign(g.gain)} (95% interval ${sign(g.low)} to ${sign(g.high)})`
