import { useEffect, useState } from 'react'
import { useApi, type Circuit as C } from '../api'
import { useStore } from '../store'
import { Shell, Status } from './Bits'

const NAMES: Record<string, string> = {
  risk: 'Latest risk', risk_mean: 'Average risk', max_risk_scaling: 'Scaling at worst case', risk_max: 'Highest risk', risk_change: 'Change in risk',
  risk_std: 'Spread of risk', max_risk_estimate: 'Worst-case risk', mahalanobis_distance: 'Scaled miss distance', miss_distance: 'Miss distance',
}
type Pick = { title: string; text: string }
export function Circuit({ onClose }: { onClose?: () => void }) {
  const eventId = useStore((s) => s.eventId), run = useStore((s) => s.run), set = useStore((s) => s.set)
  const { data: d, error, retry } = useApi<C>(`/api/circuit?run_index=${run}${eventId === null ? '' : `&event_id=${eventId}`}`)
  return (
    <Shell title="Quantum circuit" sub={d && `Event ${d.event_id} running through a trained circuit: ${d.qubits} qubits, ${d.layers} layers, ${d.parameters} trained angles`} onClose={onClose} size="full">
      <div className="seg" role="group" aria-label="Training run">{Array.from({ length: d?.runs ?? 10 }, (_, r) => r).map((r) => <button key={r} aria-pressed={run === r} onClick={() => set({ run: r })}>Run {r + 1}</button>)}</div>
      {!d ? <Status error={error} retry={retry} what="the circuit" /> : <Body d={d} />}
    </Shell>
  )
}
function Body({ d }: { d: C }) {
  const [pick, setPick] = useState<Pick | null>(null), [stage, setStage] = useState(d.layers), [auto, setAuto] = useState(false)
  useEffect(() => { if (!auto) return; if (stage >= d.layers) { setAuto(false); return } const t = setTimeout(() => setStage(stage + 1), 1100); return () => clearTimeout(t) }, [auto, stage, d.layers])
  const n = d.qubits, L = 158, row = 44, top = 34, enc = 62, LW = 254, W = L + enc + d.layers * LW + 96, H = top + n * row + 8
  const y = (q: number) => top + q * row + row / 2, x0 = (l: number) => L + enc + l * LW
  const seen = (s: number) => (s <= stage ? 1 : 0.16), alert = d.score >= d.threshold
  const press = (p: Pick) => ({ tabIndex: 0, role: 'button', 'aria-label': p.title, onClick: () => setPick(p), onKeyDown: (e: React.KeyboardEvent) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); setPick(p) } } })
  return <>
    <div className="scroll circuit">
      <svg viewBox={`0 0 ${W} ${H}`} style={{ minWidth: W * 0.86 }} role="group" aria-label="Quantum circuit diagram">
        <text x={L + 4} y={16} className="cap">Data in</text>{Array.from({ length: d.layers }, (_, l) => <text key={l} x={x0(l) + 4} y={16} className="cap">Layer {l + 1}</text>)}<text x={W - 88} y={16} className="cap">Measure</text>
        {d.features.map((f, q) => {
          const ends = [L + enc, ...Array.from({ length: d.layers }, (_, l) => x0(l + 1))]
          return (
            <g key={f}>
              <text x={0} y={y(q) - 2} className="feat">{NAMES[f] ?? f}</text><text x={0} y={y(q) + 13} className="dim">Qubit {q + 1}</text>
              <line x1={L - 14} x2={W - 92} y1={y(q)} y2={y(q)} className="wire" />
              {d.stages.map((s, k) => <g key={k} opacity={seen(k)}><circle cx={ends[k] - 11} cy={y(q)} r={8} className="orb" /><path d={slice(ends[k] - 11, y(q), 8, (1 - s[q]) / 2)} className="orb-f" /></g>)}
              <g className="gate enc" {...press({ title: `Load “${NAMES[f] ?? f}” into qubit ${q + 1}`, text: `The scaled input is ${d.inputs[q].toFixed(2)}, which turns the qubit by ${d.angles[q].toFixed(2)} radians.` })}><rect x={L} y={y(q) - 13} width={34} height={26} rx={4} /><text x={L + 17} y={y(q) + 4} textAnchor="middle">RY</text></g>
            </g>
          )
        })}
        {Array.from({ length: d.layers }, (_, l) => (
          <g key={l} opacity={seen(l + 1)}>
            {d.weights[l].map((w, q) => <g key={q} className="gate rot" {...press({ title: `Layer ${l + 1}, qubit ${q + 1}: trained rotation`, text: `Three learned angles, in radians: ${w.map((v) => v.toFixed(2)).join(', ')}.` })}><rect x={x0(l) + 4} y={y(q) - 13} width={36} height={26} rx={4} /><text x={x0(l) + 22} y={y(q) + 4} textAnchor="middle">Rot</text></g>)}
            {Array.from({ length: n }, (_, q) => { const x = x0(l) + 60 + q * 21.5, a = y(q), b = y((q + 1) % n); return <g key={q} className="cx"><line x1={x} x2={x} y1={a} y2={b} /><circle cx={x} cy={a} r={3.4} className="ctl" /><circle cx={x} cy={b} r={6.5} /><path d={`M${x - 6.5} ${b}h13M${x} ${b - 6.5}v13`} /></g> })}
          </g>
        ))}
        <g className="meter" opacity={seen(d.layers)}><rect x={W - 88} y={y(0) - 15} width={36} height={30} rx={4} /><path d={`M${W - 82} ${y(0) + 7}a12 12 0 0 1 24 0M${W - 70} ${y(0) + 7}l7 -13`} /></g>
      </svg>
    </div>
    <div className="legend"><span><svg viewBox="0 0 20 20" aria-hidden><circle cx="10" cy="10" r="8" className="orb" /><path d={slice(10, 10, 8, 0.3)} className="orb-f" /></svg>Filled share is the chance of reading 1 at that point</span><span><svg viewBox="0 0 20 20" aria-hidden className="cx"><path d="M10 3v14" /><circle cx="10" cy="3.5" r="3" className="ctl" /><circle cx="10" cy="14" r="4.5" /></svg>Links two qubits (CNOT)</span><span>Select any gate to see its values.</span></div>
    <div className="steps"><button className="btn" onClick={() => { setStage(0); setAuto(true) }}>{auto ? 'Running…' : 'Step through it'}</button><p aria-live="polite">{pick ? <><b>{pick.title}.</b> {pick.text}</> : 'Data goes in on the left. Each layer turns the qubits and links them, and only the first qubit is read at the end.'}</p></div>
    <div className="score"><div className="track"><i style={{ width: `${d.score * 100}%` }} /><em style={{ left: `${d.threshold * 100}%` }} /></div>
      <p>Score <b>{d.score.toFixed(3)}</b>. This run alerts at <b>{d.threshold.toFixed(3)}</b> or higher, so it says <b>{alert ? 'alert' : 'no alert'}</b>.</p>
      <p>It starts at {d.start.toFixed(3)}, from the latest risk alone. The circuits then move it to {d.score.toFixed(3)}. Each run averages {d.circuits} circuits, and the diagram shows the first.</p></div>
    <p className="note">Experimental, and simulated exactly on an ordinary computer rather than run on quantum hardware. It does not beat the latest-risk rule, so use the rule for alerts. The backend computes these values when you open this view.</p>
  </>
}
function slice(cx: number, cy: number, r: number, f: number) {
  const a = Math.min(0.9999, Math.max(0, f)) * Math.PI * 2
  return `M${cx} ${cy}V${cy - r}A${r} ${r} 0 ${a > Math.PI ? 1 : 0} 1 ${cx + Math.sin(a) * r} ${cy - Math.cos(a) * r}Z`
}
