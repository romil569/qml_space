import { useEffect } from 'react'
import { PLANETS } from '../bodies'
import { useStore, webgl2 } from '../store'
import { NAV, Panels } from './Panels'

/** Plain page for computers that can't run the 3D scene. Same panels, same backend. */
export function Flat() {
  const panel = useStore((s) => s.panel), set = useStore((s) => s.set)
  useEffect(() => { if (useStore.getState().panel === 'none') set({ panel: 'conjunction' }) }, [set])
  return (
    <div className="flat">
      <header>
        <h1>QML Space</h1>
        {webgl2 ? <button className="btn" onClick={() => set({ flat: false, panel: 'none', eventId: null, started: false })}>Open the 3D version</button> : <p>This browser can't show 3D graphics, so here is the 2D version.</p>}
      </header>
      <svg viewBox="0 0 960 120" role="img" aria-label="The Sun and eight planets in order. Sizes and distances are not to scale.">
        <circle cx="-20" cy="60" r="70" className="sun" />
        {PLANETS.map((p, i) => { const x = 130 + i * 108, r = 7 + Math.sqrt(p.radius) * 2.4; return <g key={p.id}><path className="wire" d={`M${x - 24} 0Q${x + 24} 60 ${x - 24} 120`} /><image href={`/textures/low/${p.tex}.webp`} x={x - 2 * r} y={54 - r} width={4 * r} height={2 * r} preserveAspectRatio="none" clipPath={`circle(${r}px at ${2 * r}px ${r}px)`} />{p.rings && <ellipse className="ring" cx={x} cy={54} rx={r * 1.8} ry={r * 0.4} />}<text x={x} y={112} textAnchor="middle">{p.name}</text></g> })}
      </svg>
      <p className="note">Not to scale.</p>
      <nav aria-label="Project">{NAV.filter(([id]) => id !== 'guide').map(([id, n]) => <button key={id} aria-pressed={panel === id} onClick={() => set({ panel: id })}>{n}</button>)}</nav>
      <Panels closable={false} />
    </div>
  )
}
