import { useEffect, useRef, useState } from 'react'
import { get, kind, useApi, type EventDetail, type EventRow } from '../api'
import { useStore } from '../store'
import { MODEL_COLOR, Risk, Shell, Status, odds } from './Bits'

const FILTERS = [
  ['All events', ''], ['Rule caught a risky event', 'outcome=high&rule=alert'], ['Rule missed a risky event', 'outcome=high&rule=clear'], ['Rule raised a false alarm', 'outcome=low&rule=alert'],
] as const
const PAGE = 6

export function Conjunction({ onClose }: { onClose?: () => void }) {
  const [filter, setFilter] = useState(1), [page, setPage] = useState(0)
  const list = useApi<{ total: number; events: EventRow[] }>(`/api/events?${FILTERS[filter][1]}&offset=${page * PAGE}&limit=${PAGE}`)
  const id = useStore((s) => s.eventId), set = useStore((s) => s.set), flat = useStore((s) => s.flat)
  const choose = (eventId: number) => set({ eventId, progress: 0, playing: !flat })
  useEffect(() => { // open on the first event so that the panel is never empty
    let live = true
    if (useStore.getState().eventId === null) get<{ events: EventRow[] }>(`/api/events?${FILTERS[1][1]}&offset=0&limit=${PAGE}`).then((r) => { if (live && r.events[0]) choose(r.events[0].id) }, () => {})
    return () => { live = false }
  }, [])
  const ev = useApi<EventDetail>(id === null ? null : `/api/events/${id}`)
  const pages = list.data ? Math.max(1, Math.ceil(list.data.total / PAGE)) : 1
  return (
    <Shell title="Conjunction Control" sub="Real close approaches recorded by ESA, with names removed" onClose={onClose} size="dock">
      <label className="field">Show<select value={filter} onChange={(e) => { setFilter(+e.target.value); setPage(0) }}>{FILTERS.map(([n], i) => <option key={n} value={i}>{n}</option>)}</select></label>
      {!list.data ? <Status error={list.error} retry={list.retry} what="events" /> : <>
        <ul className="events" aria-busy={list.stale}>
          {list.data.events.map((e) => (
            <li key={e.id}><button aria-pressed={e.id === id} onClick={() => choose(e.id)}>
              <b>Event {e.id}</b><span>{kind(e.object_type)}</span><span className="num"><Risk v={e.latest_risk} /></span>
            </button></li>
          ))}
        </ul>
        <div className="pager"><button className="btn" disabled={!page} onClick={() => setPage(page - 1)}>Previous</button><span>{(page + 1).toLocaleString('en-US')} of {pages.toLocaleString('en-US')}</span><button className="btn" disabled={page + 1 >= pages} onClick={() => setPage(page + 1)}>Next</button></div>
      </>}
      {id !== null && (!ev.data || ev.data.id !== id ? <Status error={ev.error} retry={ev.retry} what="this event" /> : <Detail ev={ev.data} flat={flat} />)}
    </Shell>
  )
}

function Detail({ ev, flat }: { ev: EventDetail; flat: boolean }) {
  const first = ev.warnings[0], last = ev.warnings.at(-1)!, speed = last.relative_speed, miss = last.miss_distance
  const set = useStore((s) => s.set)
  return (
    <div className="detail">
      <h3>Event {ev.id}: satellite and {kind(ev.object_type).toLowerCase()}</h3>
      <div className={`outcome ${ev.high_risk ? 'bad' : 'good'}`}>
        <svg viewBox="0 0 20 20" aria-hidden>{ev.high_risk ? <path d="M10 3l8 14H2zM10 8v4M10 14.5v.5" /> : <path d="M4 10.5l4 4 8-9" />}</svg>
        <div><b>{ev.high_risk ? 'True outcome: high risk' : 'True outcome: low risk'}</b><span>The final risk was <Risk v={ev.true_risk} />, {odds(ev.true_risk)}.</span></div>
      </div>
      {!flat && <Timeline span={first.time_to_tca} />}
      <h4>How the warnings changed</h4>
      <Chart ev={ev} span={first.time_to_tca} />
      <h4>What each method said, {ev.cutoff_days} days before</h4>
      <ul className="preds">
        {ev.predictions.map((p) => {
          const verdict = p.runs === 1 ? (p.alerts ? 'Alert' : 'No alert') : `${p.alerts} of ${p.runs} runs alert`
          const on = p.alerts * 2 > p.runs, right = on === ev.high_risk
          return (
            <li key={p.key} className={p.key === 'rule' ? 'main' : ''} style={{ '--c': MODEL_COLOR[p.key] } as React.CSSProperties}>
              <div><b>{p.name}</b><span>{p.role}</span></div>
              <div className="verdict"><b>{verdict}</b><span className={right ? 'ok' : 'no'}>{p.runs > 1 && 'Majority '}{right ? 'right' : 'wrong'}</span></div>
            </li>
          )
        })}
      </ul>
      <p className="note">Each trained model was run several times from different starting points. The rule is the alert to act on. These events were also used to score the first round, so this list is an illustration and not a fresh test.</p>
      <button className="btn" onClick={() => set({ panel: 'circuit' })}>See this event in the quantum circuit</button>
      <dl className="facts">
        {miss != null && <><dt>Predicted miss distance</dt><dd>{(miss / 1000).toFixed(1)} km</dd></>}
        {speed != null && <><dt>Relative speed</dt><dd>{(speed / 1000).toFixed(1)} km/s</dd></>}
        <dt>Satellite's mean height</dt><dd>{Math.round(ev.geometry.t_j2k_sma - 6378).toLocaleString('en-US')} km</dd>
      </dl>
      {!flat && <p className="note">Orbit animation is illustrative. Orbit sizes, shapes and the crossing angle come from this event. The position over Earth, the timing, and the objects' look and size do not, because ESA removed the identities.</p>}
    </div>
  )
}

function Timeline({ span }: { span: number }) {
  const progress = useStore((s) => s.progress), playing = useStore((s) => s.playing), set = useStore((s) => s.set), left = span * (1 - progress)
  return (
    <div className="timeline">
      <button className="btn" onClick={() => set(playing ? { playing: false } : { playing: true, progress: progress >= 1 ? 0 : progress })}>{playing ? 'Pause' : progress >= 1 ? 'Replay' : 'Play'}</button>
      <input type="range" min={0} max={1} step={0.001} value={progress} aria-label="Time until closest approach" aria-valuetext={`${left.toFixed(1)} days before`} onChange={(e) => set({ progress: +e.target.value, playing: false })} />
      <output className="num">{left < 0.05 ? 'Closest approach' : `${left.toFixed(1)} days before`}</output>
    </div>
  )
}

function Chart({ ev, span }: { ev: EventDetail; span: number }) {
  const ref = useRef<SVGSVGElement>(null), [hover, setHover] = useState<number | null>(null)
  const progress = useStore((s) => (s.flat ? -1 : s.progress))
  const W = 400, H = 210, L = 44, R = 14, T = 14, B = 34
  const all = [...ev.warnings.map((w) => w.risk), ev.true_risk], lo = Math.max(-30, Math.min(-9, Math.floor(Math.min(...all)) - 1)), hi = Math.max(-3, Math.ceil(Math.max(...all)))
  const x = (d: number) => L + (1 - d / span) * (W - L - R), y = (r: number) => T + ((hi - r) / (hi - lo)) * (H - T - B)
  const step = Math.ceil((hi - lo) / 4), ticks = Array.from({ length: Math.floor((hi - lo) / step) + 1 }, (_, i) => hi - i * step)
  const pts = ev.warnings.map((w) => [x(w.time_to_tca), y(w.risk)] as const)
  const move = (e: React.PointerEvent) => { const r = ref.current!.getBoundingClientRect(), mx = ((e.clientX - r.left) / r.width) * W; setHover(pts.reduce((b, p, i) => (Math.abs(p[0] - mx) < Math.abs(pts[b][0] - mx) ? i : b), 0)) }
  const w = hover === null ? null : ev.warnings[hover], cut = x(Math.min(span, ev.cutoff_days))
  return (
    <figure className="chart">
      <svg ref={ref} viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Collision risk in each warning, by days before closest approach" onPointerMove={move} onPointerDown={move} onPointerLeave={() => setHover(null)}>
        {ticks.map((t) => <g key={t}><line className="grid" x1={L} x2={W - R} y1={y(t)} y2={y(t)} /><text x={L - 7} y={y(t) + 4} textAnchor="end">10<tspan dy="-5" fontSize="9">{String(t).replace('-', '−')}</tspan></text></g>)}
        <rect className="hidden" x={cut} y={T} width={W - R - cut} height={H - T - B} />
        <line className="limit" x1={L} x2={W - R} y1={y(ev.threshold)} y2={y(ev.threshold)} /><text className="limit-t" x={L + 5} y={y(ev.threshold) + (y(ev.threshold) > H - B - 18 ? -6 : 14)}>High-risk line</text>
        <polyline className="line" points={pts.map((p) => p.join()).join(' ')} />
        {pts.map((p, i) => <circle key={i} className="dot" cx={p[0]} cy={p[1]} r={hover === i ? 5.5 : 4} />)}
        <circle className={ev.high_risk ? 'end bad' : 'end good'} cx={x(0)} cy={y(Math.max(lo, ev.true_risk))} r={6} />
        <text x={W - R - 10} y={T + 12} textAnchor="end">Not shown to any method</text>
        {progress >= 0 && <line className="now" x1={x(span * (1 - progress))} x2={x(span * (1 - progress))} y1={T} y2={H - B} />}
        {[...new Set([Math.floor(span), Math.round(span / 2), ev.cutoff_days, 0])].map((d) => <text key={d} x={x(d)} y={H - 15} textAnchor={d ? 'middle' : 'end'}>{d}</text>)}
        <text x={(L + W - R) / 2} y={H - 1} textAnchor="middle">Days before closest approach</text>
      </svg>
      {w && <div className="tip" style={{ left: `${Math.min(68, Math.max(2, (pts[hover!][0] / W) * 100 - 16))}%` }}><b>{w.time_to_tca.toFixed(1)} days before</b><span>Risk <Risk v={w.risk} /></span><span>{odds(w.risk)}</span></div>}
      <figcaption><span className="key l" />Risk in each warning<span className={`key e ${ev.high_risk ? 'bad' : 'good'}`} />True final risk</figcaption>
      <details><summary>Show as a table</summary><table><thead><tr><th>Days before</th><th>Risk</th><th>Miss distance</th></tr></thead><tbody>{ev.warnings.map((v, i) => <tr key={i}><td>{v.time_to_tca.toFixed(2)}</td><td><Risk v={v.risk} /></td><td>{v.miss_distance == null ? 'Not given' : `${(v.miss_distance / 1000).toFixed(1)} km`}</td></tr>)}</tbody></table></details>
    </figure>
  )
}
