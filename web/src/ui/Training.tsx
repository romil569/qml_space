import { useRef, useState } from 'react'
import { useApi, type Training as T } from '../api'
import { Shell, Status } from './Bits'

export function Training({ onClose }: { onClose?: () => void }) {
  const { data: d, error, retry } = useApi<T>('/api/training')
  return (
    <Shell title="Quantum model training" sub="First-round quantum model, averages of five training runs" onClose={onClose} size="wide">
      {!d ? <Status error={error} retry={retry} what="training curves" /> : <>
        <Plot title="Error while training (lower is better)" d={d} series={[['train_loss', 'Training events', 'var(--rule)'], ['val_loss', 'Held-out events', 'var(--quantum)']]} />
        <Plot title="PR-AUC on held-out events (higher is better)" d={d} series={[['val_pr_auc', 'Held-out events', 'var(--quantum)']]} />
        <p className="note">The improved model uses the same circuit, but starts from the latest risk and learns a correction. These curves are from before that change.</p>
        <p className="note">These PR-AUC values can't be compared with scores on the test events or the unused events. Only {d.high_risk} of the {d.events.toLocaleString('en-US')} training events were high risk ({((d.high_risk / d.events) * 100).toFixed(1)}%), so the same skill gives a much lower number here.</p>
      </>}
    </Shell>
  )
}
type K = 'train_loss' | 'val_loss' | 'val_pr_auc'
function Plot({ title, d, series }: { title: string; d: T; series: [K, string, string][] }) {
  const [h, setH] = useState<number | null>(null), ref = useRef<SVGSVGElement>(null)
  const W = 620, H = 210, L = 40, R = 12, Tt = 10, B = 34, c = d.curve, max = Math.ceil(Math.max(...c.flatMap((p) => series.map(([k]) => p[k]))) * 10) / 10, end = c.at(-1)!.step
  const x = (s: number) => L + (s / end) * (W - L - R), y = (v: number) => Tt + (1 - v / max) * (H - Tt - B)
  const move = (e: React.PointerEvent) => { const r = ref.current!.getBoundingClientRect(), s = (((e.clientX - r.left) / r.width) * W - L) / (W - L - R) * end; setH(c.reduce((b, p, i) => (Math.abs(p.step - s) < Math.abs(c[b].step - s) ? i : b), 0)) }
  return (
    <figure className="chart">
      <h3>{title}</h3>
      {series.length > 1 && <figcaption>{series.map(([k, n, col]) => <span key={k}><span className="key l" style={{ background: col }} />{n}</span>)}</figcaption>}
      <svg ref={ref} viewBox={`0 0 ${W} ${H}`} role="img" aria-label={title} onPointerMove={move} onPointerDown={move} onPointerLeave={() => setH(null)}>
        {[0, 0.5, 1].map((f) => <g key={f}><line className="grid" x1={L} x2={W - R} y1={y(f * max)} y2={y(f * max)} /><text x={L - 7} y={y(f * max) + 4} textAnchor="end">{(f * max).toFixed(2)}</text></g>)}
        {[0, end / 3, (2 * end) / 3, end].map((s) => <text key={s} x={x(s)} y={H - 16} textAnchor={s === end ? 'end' : 'middle'}>{Math.round(s)}</text>)}<text x={(L + W) / 2} y={H - 1} textAnchor="middle">Training step</text>
        {series.map(([k, , col]) => <polyline key={k} className="line" style={{ stroke: col }} points={c.map((p) => `${x(p.step)},${y(p[k])}`).join(' ')} />)}
        {h !== null && <><line className="now" x1={x(c[h].step)} x2={x(c[h].step)} y1={Tt} y2={H - B} />{series.map(([k, , col]) => <circle key={k} className="dot" style={{ fill: col }} cx={x(c[h].step)} cy={y(c[h][k])} r={5} />)}</>}
      </svg>
      {h !== null && <div className="tip" style={{ left: `${Math.min(70, Math.max(2, (x(c[h].step) / W) * 100 - 12))}%` }}><b>Step {c[h].step}</b>{series.map(([k, n]) => <span key={k}>{n}: {c[h][k].toFixed(3)}</span>)}</div>}
      <details><summary>Show as a table</summary><table><thead><tr><th>Step</th>{series.map(([k, n]) => <th key={k}>{n}</th>)}</tr></thead><tbody>{c.map((p) => <tr key={p.step}><td>{p.step}</td>{series.map(([k]) => <td key={k}>{p[k].toFixed(3)}</td>)}</tr>)}</tbody></table></details>
    </figure>
  )
}
