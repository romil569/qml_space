import { useEffect, useRef, useState } from 'react'
import { AU_KM, PLANETS, UNIT_KM, byId } from '../bodies'
import { illustrative, radius } from '../ephemeris'
import { DEEP, deepById } from '../deep'
import { FACTS } from '../facts'
import { cancelAutopilot, flyTo, orbit } from '../scene/Flight'
import { loading } from '../scene/textures'
import { sim } from '../sim'
import { startSound } from '../sound'
import { useStore } from '../store'
import { Licence } from './Gallery'
import { NAV, Panels } from './Panels'
import { Photo } from './Photo'

const STOPS: [string, string][] = [['sun', 'Sun'], ['mercury', 'Mercury'], ['venus', 'Venus'], ['earth', 'Earth'], ['moon', 'Moon'], ['mars', 'Mars'], ['belt', 'Asteroid belt'], ...PLANETS.slice(4).map((p) => [p.id, p.name] as [string, string])]
const nameOf = (id: string) => STOPS.find((s) => s[0] === id)?.[1] ?? byId.get(id)?.name ?? deepById.get(id)?.name ?? id
const touch = matchMedia('(pointer: coarse)').matches

export function Loader() {
  const [{ active, progress }, setP] = useState({ active: true, progress: 0 }), started = useStore((s) => s.started), set = useStore((s) => s.set), [top, setTop] = useState(0), [ok, setOk] = useState(false)
  useTick(() => { const a = loading.done < loading.total, p = loading.total ? (loading.done / loading.total) * 100 : 0; setP((o) => (o.active === a && o.progress === p ? o : { active: a, progress: p })) })
  useEffect(() => { setTop((t) => Math.max(t, progress)) }, [progress])
  useEffect(() => { if (active || top < 1) return; const t = setTimeout(() => setOk(true), 500); return () => clearTimeout(t) }, [active, top])
  useEffect(() => { const t = setTimeout(() => setOk(true), 45000); return () => clearTimeout(t) }, []) // never trap anyone here
  if (started) return null
  return (
    <div className="loader">
      <h1>QML Space</h1>
      <p>Fly the solar system, then see how well a quantum model predicts real satellite close calls.</p>
      {ok ? <button className="btn go" autoFocus onClick={() => { (document.activeElement as HTMLElement)?.blur(); startSound(); set({ started: true }) }}>Start flying</button>
        : <div className="load" role="progressbar" aria-label="Loading" aria-valuenow={Math.round(top)}><i style={{ width: `${top}%` }} /><span>Loading {Math.round(top)}%</span></div>}
      <p className="hint">{touch ? 'Steer with the left stick. Set your speed with the buttons on the right.' : 'Drag to steer. Hold W to speed up, S to slow down.'}</p>
      <button className="link" onClick={() => set({ flat: true, panel: 'conjunction' })}>Use the simple 2D version</button>
    </div>
  )
}

const km = (v: number) => (v >= 1e6 ? `${(v / 1e6).toLocaleString('en-US', { maximumFractionDigits: v >= 1e8 ? 0 : 1 })} million km` : `${Math.round(v).toLocaleString('en-US')} km`)
/** Runs a few times a second, straight to the page, so React stays idle. */
function useTick(f: () => void) { const r = useRef(f); r.current = f; useEffect(() => { r.current(); const t = setInterval(() => r.current(), 120); return () => clearInterval(t) }, []) }
const put = (e: HTMLElement | null, s: string) => { if (e && e.textContent !== s) e.textContent = s }

export function Hud() {
  const s = useStore(), [open, setOpen] = useState<'fly' | 'time' | 'set' | null>(null), root = useRef<HTMLDivElement>(null), encounter = s.eventId !== null
  useEffect(() => {
    if (!open) return
    const away = (e: Event) => { if (e instanceof KeyboardEvent ? e.key === 'Escape' : !(e.target as HTMLElement).closest('.pop')) setOpen(null) }
    addEventListener('pointerdown', away); addEventListener('keydown', away); return () => { removeEventListener('pointerdown', away); removeEventListener('keydown', away) }
  }, [open])
  if (!s.started) return <Loader />
  if (s.photo) return <div className="hud"><Photo /></div>
  const deep = deepById.get(s.target ?? s.nearest)
  const go = (id: string) => { setOpen(null); s.set({ panel: 'none', eventId: null }); flyTo(id) }, tog = (k: 'fly' | 'time' | 'set') => setOpen(open === k ? null : k)
  return (
    <div ref={root} className={`hud ${s.panel !== 'none' ? 'busy' : ''} ${s.view}`}
      // After a mouse click, give the keyboard back to flying, so Space brakes instead of pressing the button again.
      onClick={(e) => { const t = e.target as HTMLElement; if (e.detail > 0 && !t.closest('dialog')) t.closest('button')?.blur() }}>
      <div className="top">
        <div className="where"><b>{s.target ? `Flying to ${nameOf(s.target)}` : encounter ? 'Watching a close approach' : `Near ${nameOf(s.nearest)}`}</b><span>{encounter ? 'Orbit animation is illustrative' : deep ? 'Position, size and distance are artistic' : s.scale === 'true' ? 'True scale: real sizes and distances' : 'Cinematic scale: sizes and distances are compressed'}</span></div>
        <nav aria-label="Project">{NAV.map(([id, n]) => <button key={id} aria-pressed={s.panel === id} onClick={() => { setOpen(null); if (id === 'conjunction') cancelAutopilot(); s.set(s.panel === id ? { panel: 'none', eventId: null } : { panel: id, ...(id !== 'conjunction' && id !== 'circuit' && { eventId: null }) }) }}>{n}</button>)}</nav>
      </div>
      {!encounter && s.card && s.panel === 'none' && <Card id={s.target ?? s.nearest} />}
      {!encounter && <div className="bottom">
        <Telemetry />
        <div className="acts">
          <div className="pop"><button className="cell" aria-expanded={open === 'time'} onClick={() => tog('time')}><Clock /></button>{open === 'time' && <Time />}</div>
          <div className="pop"><button className="btn" aria-expanded={open === 'set'} onClick={() => tog('set')}>Display</button>{open === 'set' && <Settings />}</div>
          <button className="btn" onClick={() => { setOpen(null); s.set({ photo: true, panel: 'none' }) }}>Photo mode</button>
          <button className="btn" aria-pressed={s.card} onClick={() => s.set({ card: !s.card })}>Facts</button>
          <button className="btn" onClick={() => { orbit.yaw = orbit.pitch = 0; s.set({ view: s.view === 'chase' ? 'cockpit' : 'chase' }) }}>{s.view === 'chase' ? 'Cockpit' : 'Outside'}</button>
          <div className="pop">
            {open === 'fly' && <div className="drop fly" role="group" aria-label="Autopilot destinations">
              {([['Solar system', STOPS.filter(([id]) => s.scale !== 'true' || id !== 'belt')], ...(['Nebulae', 'Galaxies', 'Deep fields'] as const).map((g) => [g, DEEP.filter((d) => d.group === g).map((d) => [d.id, d.name])])] as [string, [string, string][]][]).map(([g, l]) => <section key={g}><h3>{g}</h3><ul>{l.map(([id, n]) => <li key={id}><button onClick={() => go(id)}>{n}</button></li>)}</ul></section>)}
              <p>Nebulae and galaxies lie in their real directions. Their distances and sizes here are artistic.</p>
            </div>}
            <button className="btn go" aria-expanded={open === 'fly'} onClick={() => (s.target ? cancelAutopilot() : tog('fly'))}>{s.target ? 'Stop autopilot' : 'Fly to'}</button>
          </div>
        </div>
      </div>}
      {touch && !encounter && s.panel === 'none' && <Touch />}
      <Panels />
    </div>
  )
}

function Clock() {
  const a = useRef<HTMLElement>(null), b = useRef<HTMLElement>(null)
  useTick(() => { const d = new Date(sim.ms); put(a.current, `${d.toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' })} ${d.toISOString().slice(11, 16)} UTC`); put(b.current, RATES.find((r) => r[0] === sim.rate)?.[1] ?? '') })
  return <><span ref={b} /><b ref={a} className="num" /></>
}
const RATES: [number, string][] = [[0, 'Paused'], [1, 'Real time'], [60, '1 minute per second'], [3600, '1 hour per second'], [86400, '1 day per second']]
const LO = Date.UTC(1950, 0, 1), HI = Date.UTC(2100, 0, 1)
function Time() {
  const [, redraw] = useState(0), base = useRef(sim.ms), [day, setDay] = useState(0), box = useRef<HTMLInputElement>(null)
  const jump = (ms: number, keep = false) => { cancelAutopilot(); sim.ms = Math.min(HI, Math.max(LO, ms)); if (!keep) { base.current = sim.ms; setDay(0) } redraw((n) => n + 1) }
  useTick(() => { if (box.current && document.activeElement !== box.current) box.current.value = new Date(sim.ms).toISOString().slice(0, 16) })
  return (
    <div className="drop time" role="group" aria-label="Date and time">
      <label>Date and time (UTC)<input ref={box} type="datetime-local" min="1950-01-01T00:00" max="2100-01-01T00:00" onChange={(e) => { const t = Date.parse(`${e.target.value}Z`); if (t >= LO && t <= HI) jump(t) }} /></label>
      <label><span>Move by up to a year <output className="num">{day === 0 ? 'no change' : `${day > 0 ? '+' : '−'}${Math.abs(day)} days`}</output></span><input type="range" min={-365} max={365} value={day} onChange={(e) => { setDay(+e.target.value); jump(base.current + +e.target.value * 864e5, true) }} /></label>
      <div className="opts" role="group" aria-label="Clock speed">{RATES.map(([r, n]) => <button key={r} aria-pressed={sim.rate === r} onClick={() => { sim.rate = r; base.current = sim.ms; setDay(0); redraw((v) => v + 1) }}>{n}</button>)}</div>
      <button className="btn" onClick={() => jump(Date.now())}>Go to now</button>
      <p>Planets, the Moon and Jupiter's four big moons are where they really are on this date. Other moons are placed for illustration.</p>
    </div>
  )
}
const Q = [['low', 'Low', 'Older laptops and phones'], ['high', 'High', 'Most laptops'], ['ultra', 'Ultra', 'Gaming laptops. Loads the largest maps, about 65 MB']] as const
const SCALES = [['cinematic', 'Cinematic', 'Compressed, so everything is easy to reach'], ['true', 'True scale', 'Real sizes and distances. Space is mostly empty']] as const
function Settings() {
  const s = useStore()
  const Row = ({ on, name, hint, go }: { on: boolean; name: string; hint: string; go: () => void }) => <button role="radio" aria-checked={on} onClick={go}><b>{name}</b><span>{hint}</span></button>
  return (
    <div className="drop set">
      <div role="radiogroup" aria-label="Picture quality"><h3>Picture quality</h3>{Q.map(([k, n, h]) => <Row key={k} on={s.quality === k} name={n} hint={h} go={() => s.set({ quality: k })} />)}</div>
      <div role="radiogroup" aria-label="Scale"><h3>Scale</h3>{SCALES.map(([k, n, h]) => <Row key={k} on={s.scale === k} name={n} hint={h} go={() => { cancelAutopilot(); s.set({ scale: k }) }} />)}</div>
      <label className="check"><input type="checkbox" checked={s.orbits} onChange={(e) => s.set({ orbits: e.target.checked })} />Orbit lines</label>
      <label className="check"><input type="checkbox" checked={!s.mute} onChange={(e) => s.set({ mute: !e.target.checked })} />Sound</label>
    </div>
  )
}
function Card({ id }: { id: string }) { const d = deepById.get(id); return d ? <DeepCard d={d} /> : <BodyCard id={id} /> }
function DeepCard({ d }: { d: (typeof DEEP)[number] }) {
  const set = useStore((s) => s.set)
  return (
    <aside className="card" aria-label={`Facts about ${d.name}`}>
      <header><h2>{d.name}</h2><button className="icon" aria-label="Close facts" onClick={() => set({ card: false })}><svg viewBox="0 0 20 20" aria-hidden><path d="M4 4l12 12M16 4L4 16" /></svg></button></header>
      <p className="say">{d.about}</p>
      <dl>{d.rows.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}<div><dt>Photo by</dt><dd>{d.telescope}</dd></div></dl>
      <p className="art">Only its direction in the sky is real. Its position, size, distance and depth here are artistic.</p>
      <p>{d.colour}</p>
      <p>Credit: {d.credit}. <Licence d={d} />. <a href={d.source} target="_blank" rel="noreferrer">Source</a></p>
    </aside>
  )
}
function BodyCard({ id }: { id: string }) {
  const s = useStore(), b = byId.get(id), f = FACTS[id], now = useRef<HTMLElement>(null), au = b && !b.parent
  useTick(() => { const d = sim.sky.au.get(id); if (d) put(now.current, au ? `${d.toFixed(3)} AU, ${km(d * AU_KM)}` : km(d)) })
  const rows: [string, string][] = f?.rows ?? (b ? [['Diameter', km(b.km * 2)], [`Average distance from ${nameOf(b.parent!)}`, km(b.au)], ['One orbit', `${b.days.toFixed(1)} days`]] : [])
  return (
    <aside className="card" aria-label={`Facts about ${nameOf(id)}`}>
      <header><h2>{nameOf(id)}</h2><button className="icon" aria-label="Close facts" onClick={() => s.set({ card: false })}><svg viewBox="0 0 20 20" aria-hidden><path d="M4 4l12 12M16 4L4 16" /></svg></button></header>
      <dl>{rows.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}{(au || id === 'moon' || (b && !illustrative(id))) && <div className="now"><dt>Distance from {b!.parent ? nameOf(b!.parent) : 'Sun'} on this date</dt><dd ref={now} /></div>}</dl>
      {id === 'belt' && <p>Rocks are drawn far closer together than in life. The real belt is almost empty space between Mars and Jupiter.</p>}
      {f?.note && <p>{f.note}</p>}{b && illustrative(id) && <p>This moon's place along its orbit is illustrative.</p>}
      {(f || b) && <p>Source: <a href={f?.source ?? 'https://nssdc.gsfc.nasa.gov/planetary/factsheet/'} target="_blank" rel="noreferrer">NASA fact sheets</a></p>}
    </aside>
  )
}
function Telemetry() {
  const what = useRef<HTMLElement>(null), bar = useRef<HTMLElement>(null), thr = useRef<HTMLElement>(null), alt = useRef<HTMLElement>(null), spd = useRef<HTMLElement>(null)
  useTick(() => {
    const st = useStore.getState(), real = st.scale === 'true', t = sim.autopilot ? 1 : sim.throttle, fast = (sim.boost && t > 0) || sim.warp > 0.1, id = st.target ?? sim.nearest, R = radius(id, real), d = Math.max(0, sim.pos.distanceTo(sim.bodies.get(id) ?? sim.pos) - R)
    if (bar.current) { bar.current.style.transform = `scaleX(${sim.autopilot || t})`; bar.current.dataset.boost = String(fast) }
    put(thr.current, sim.autopilot ? `Autopilot ${Math.round(sim.autopilot * 100)}%` : `${Math.round(t * 100)}%${fast ? ', sci-fi boost' : ''}`)
    const deep = deepById.get(id); put(what.current, deep && innerWidth > 600 ? 'Distance (artistic)' : deep ? 'Distance' : 'Height'); put(alt.current, deep ? `${((d + R) / (R * 2 * deep.aspect)).toFixed(1)} × its width` : real ? km(d * UNIT_KM) : `${(d / R).toFixed(1)} × its radius`); put(spd.current, real ? `${km(sim.speed * UNIT_KM)}/s` : sim.speed < 0.05 ? 'Stopped' : `${sim.speed.toFixed(0)} units/s`)
  })
  return <dl className="tele"><div><dt ref={what}>Height</dt><dd ref={alt} className="num" /></div><div><dt>Speed</dt><dd ref={spd} className="num" /></div><div className="thr"><dt>Throttle</dt><dd ref={thr} className="num" /><i><i ref={bar} /></i></div></dl>
}

function Touch() {
  const knob = useRef<HTMLDivElement>(null), I = sim.input
  useEffect(() => () => { I.stickX = I.stickY = 0; ['KeyW', 'KeyS', 'TouchBoost'].forEach((k) => I.keys.delete(k)) }, [I])
  const move = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!e.currentTarget.hasPointerCapture(e.pointerId)) return
    const r = e.currentTarget.getBoundingClientRect(); let x = ((e.clientX - r.left) / r.width) * 2 - 1, y = ((e.clientY - r.top) / r.height) * 2 - 1; const l = Math.hypot(x, y); if (l > 1) { x /= l; y /= l }
    I.stickX = x; I.stickY = y; knob.current!.style.transform = `translate(${x * 36}px,${y * 36}px)`
    if (sim.autopilot && l > 0.3) cancelAutopilot()
  }
  const end = () => { I.stickX = I.stickY = 0; knob.current!.style.transform = '' }
  const hold = (k: string) => ({ onPointerDown: (e: React.PointerEvent) => { (e.target as HTMLElement).setPointerCapture(e.pointerId); if (sim.autopilot) cancelAutopilot(); I.keys.add(k) }, onPointerUp: () => I.keys.delete(k), onPointerCancel: () => I.keys.delete(k), onContextMenu: (e: React.MouseEvent) => e.preventDefault() })
  return <>
    <div className="stick" aria-label="Steering stick" onPointerDown={(e) => { e.currentTarget.setPointerCapture(e.pointerId); move(e) }} onPointerMove={move} onPointerUp={end} onPointerCancel={end}><div ref={knob} /></div>
    <div className="pedals"><button {...hold('KeyW')}>Faster</button><button {...hold('KeyS')}>Slower</button><button {...hold('TouchBoost')}>Sci-fi boost</button></div>
  </>
}
