import { useApi, type Results as R } from '../api'
import { MODEL_COLOR, Shell, Status } from './Bits'
const COLS = [['pr_auc', 'PR-AUC'], ['recall', 'Recall'], ['precision', 'Precision'], ['f1', 'F1']] as const

export function Results({ onClose }: { onClose?: () => void }) {
  const { data: d, error, retry } = useApi<R>('/api/results')
  return (
    <Shell title="Model results" sub={d && `${d.events.toLocaleString('en-US')} test events the models never trained on, ${d.high_risk} of them high risk`} onClose={onClose} size="wide">
      {!d ? <Status error={error} retry={retry} what="results" /> : <Body d={d} />}
    </Shell>
  )
}
function Body({ d }: { d: R }) {
  const by = (k: string) => d.models.find((m) => m.key === k)!, q = by('quantum').metrics, r = by('rule').metrics, diff = d.quantum_minus_other_pr_auc.rule
  const loses = COLS.filter(([k]) => q[k].mean < r[k].mean).map(([, n]) => n), wins = COLS.filter(([k]) => q[k].mean > r[k].mean).map(([, n]) => n)
  const beats = q.pr_auc.mean > r.pr_auc.mean
  return <>
    <p className="lead">{beats ? 'The quantum model ranks events better than the rule.' : 'The quantum model does not beat the simple rule.'}</p>
    <p>The rule assumes the risk in the latest warning won't change, and it scores {r.pr_auc.mean.toFixed(3)} on PR-AUC against {q.pr_auc.mean.toFixed(3)} for the quantum model. {loses.length > 0 && `The quantum model is behind on ${list(loses)}`}{loses.length > 0 && wins.length > 0 && `, and ahead only on ${list(wins)}`}{loses.length > 0 && '. '}Use the rule as the main alert and treat the quantum model as an experiment.</p>
    <div className="scroll">
      <table className="results">
        <thead><tr><th scope="col">Method</th>{COLS.map(([k, n]) => <th key={k} scope="col">{n}</th>)}</tr></thead>
        <tbody>{d.models.map((m) => (
          <tr key={m.key} className={m.key === 'rule' ? 'main' : ''} style={{ '--c': MODEL_COLOR[m.key] } as React.CSSProperties}>
            <th scope="row"><b>{m.name}</b><span>{m.role}</span></th>
            {COLS.map(([k]) => { const v = m.metrics[k]; return <td key={k}><b>{v.mean.toFixed(3)}</b><i className="bar"><i style={{ width: `${v.mean * 100}%` }} /></i><span>{v.sd > 0 ? `± ${v.sd.toFixed(3)}` : 'Fixed rule'}</span></td> })}
          </tr>
        ))}</tbody>
      </table>
    </div>
    <p className="note">Trained models show the average of {d.seeds} runs, and ± is how much the runs varied. Bars run from 0 to 1.</p>
    <h3>How to read these</h3>
    <dl className="terms">
      <dt>PR-AUC</dt><dd>How well a method ranks risky events above safe ones. This is the fairest single score when risky events are rare.</dd>
      <dt>Recall</dt><dd>The share of truly risky events it caught.</dd>
      <dt>Precision</dt><dd>The share of its alerts that were truly risky.</dd>
      <dt>F1</dt><dd>One number that balances recall and precision.</dd>
    </dl>
    {diff && <p className="note">Across resampled test sets, the quantum model's PR-AUC minus the rule's is {sign(diff.median)}, with a likely range from {sign(diff.low)} to {sign(diff.high)}.{diff.low < 0 && diff.high > 0 && ' The range includes zero, so the gap could be chance.'}</p>}
    <p className="note">Accuracy is left out because it misleads here: always answering “low risk” would score {(d.majority_accuracy * 100).toFixed(1)}% and catch nothing.</p>
  </>
}
const list = (a: string[]) => (a.length < 2 ? a.join('') : `${a.slice(0, -1).join(', ')} and ${a.at(-1)}`)
const sign = (v: number) => (v < 0 ? '−' : '+') + Math.abs(v).toFixed(3)
