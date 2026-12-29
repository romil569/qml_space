import { useEffect, useRef, useState } from 'react'
import { useProgress } from '@react-three/drei'
import { PLANETS, byId } from '../bodies'
import { cancelAutopilot, flyTo, orbit } from '../scene/Flight'
import { sim } from '../sim'
import { useStore } from '../store'
import { NAV, Panels } from './Panels'

const STOPS: [string, string][] = [['sun', 'Sun'], ['mercury', 'Mercury'], ['venus', 'Venus'], ['earth', 'Earth'], ['moon', 'Moon'], ['mars', 'Mars'], ['belt', 'Asteroid belt'], ...PLANETS.slice(4).map((p) => [p.id, p.name] as [string, string])]
const nameOf = (id: string) => STOPS.find((s) => s[0] === id)?.[1] ?? byId.get(id)?.name ?? id
const touch = matchMedia('(pointer: coarse)').matches

export function Loader() {
  const { active, progress } = useProgress(), started = useStore((s) => s.started), set = useStore((s) => s.set), [top, setTop] = useState(0), [ok, setOk] = useState(false)
  useEffect(() => { setTop((t) => Math.max(t, progress)) }, [progress])
  useEffect(() => { if (active || top < 1) return; const t = setTimeout(() => setOk(true), 500); return () => clearTimeout(t) }, [active, top])
  useEffect(() => { const t = setTimeout(() => setOk(true), 45000); return () => clearTimeout(t) }, []) // never trap anyone here
  if (started) return null
  return (
    <div className="loader">
      <h1>QML Space</h1>
      <p>Fly the solar system, then see how well a quantum model predicts real satellite close calls.</p>
      {ok ? <button className="btn go" autoFocus onClick={() => { (document.activeElement as HTMLElement)?.blur(); set({ started: true }) }}>Start flying</button>
        : <div className="load" role="progressbar" aria-label="Loading" aria-valuenow={Math.round(top)}><i style={{ width: `${top}%` }} /><span>Loading {Math.round(top)}%</span></div>}
      <p className="hint">{touch ? 'Steer with the left stick. Set your speed with the buttons on the right.' : 'Drag to steer. Hold W to speed up, S to slow down.'}</p>
      <button className="link" onClick={() => set({ flat: true, panel: 'conjunction' })}>Use the simple 2D version</button>
    </div>
  )
}

export function Hud() {
  const s = useStore(), [menu, setMenu] = useState(false), encounter = s.eventId !== null
  if (!s.started) return <Loader />
  const go = (id: string) => { setMenu(false); s.set({ panel: 'none', eventId: null }); flyTo(id) }
  return (
    <div className={`hud ${s.panel !== 'none' ? 'busy' : ''} ${s.view}`}>
      <div className="top">
        <div className="where"><b>{s.target ? `Flying to ${nameOf(s.target)}` : encounter ? 'Watching a close approach' : `Near ${nameOf(s.nearest)}`}</b><span>{encounter ? 'Orbit animation is illustrative' : 'Sizes and distances are compressed'}</span></div>
        <nav aria-label="Project">{NAV.map(([id, n]) => <button key={id} aria-pressed={s.panel === id} onClick={() => { if (id === 'conjunction') cancelAutopilot(); s.set(s.panel === id ? { panel: 'none', eventId: null } : { panel: id, ...(id !== 'conjunction' && id !== 'circuit' && { eventId: null }) }) }}>{n}</button>)}</nav>
      </div>
      {!encounter && <div className="bottom">
        <Gauge />
        <div className="acts">
          <div className="menu">
            {menu && <ul role="menu" aria-label="Autopilot destinations">{STOPS.map(([id, n]) => <li key={id} role="none"><button role="menuitem" onClick={() => go(id)}>{n}</button></li>)}</ul>}
            <button className="btn go" aria-expanded={menu} onClick={() => (s.target ? cancelAutopilot() : setMenu(!menu))}>{s.target ? 'Stop autopilot' : 'Autopilot'}</button>
          </div>
          <button className="btn" onClick={() => { orbit.yaw = orbit.pitch = 0; s.set({ view: s.view === 'chase' ? 'cockpit' : 'chase' }) }}>{s.view === 'chase' ? 'Cockpit view' : 'Outside view'}</button>
          <button className="btn" aria-pressed={s.orbits} onClick={() => s.set({ orbits: !s.orbits })}>Orbit lines</button>
          <button className="btn" aria-pressed={s.quality === 'low'} onClick={() => s.set({ quality: s.quality === 'low' ? 'high' : 'low' })}>Low graphics</button>
        </div>
      </div>}
      {touch && !encounter && s.panel === 'none' && <Touch />}
      <Panels />
    </div>
  )
}

function Gauge() {
  const bar = useRef<HTMLElement>(null), txt = useRef<HTMLElement>(null)
  useEffect(() => {
    let id = 0
    const f = () => {
      id = requestAnimationFrame(f)
      const t = sim.autopilot ? 1 : sim.throttle
      if (bar.current) { bar.current.style.transform = `scaleX(${t})`; bar.current.dataset.boost = String(sim.boost && t > 0) }
      const s = sim.autopilot ? `Autopilot ${Math.round(sim.autopilot * 100)}%` : `Throttle ${Math.round(t * 100)}%${sim.boost && t > 0 ? ', boost' : ''}`
      if (txt.current && txt.current.textContent !== s) txt.current.textContent = s
    }
    f(); return () => cancelAnimationFrame(id)
  }, [])
  return <div className="gauge"><span ref={txt} className="num" /><i><i ref={bar} /></i></div>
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
    <div className="pedals"><button {...hold('KeyW')}>Faster</button><button {...hold('KeyS')}>Slower</button><button {...hold('TouchBoost')}>Boost</button></div>
  </>
}
