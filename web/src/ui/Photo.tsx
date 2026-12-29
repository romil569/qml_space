import { useEffect, useState } from 'react'
import { deepById } from '../deep'
import { pilot } from '../scene/fly'
import { orbit } from '../scene/Flight'
import { sim } from '../sim'
import { useStore } from '../store'

/** Hides the interface and saves what the camera sees. Only this small bar stays, and it is never in the saved picture. */
export function Photo() {
  const set = useStore((s) => s.set), nearest = useStore((s) => s.nearest), [note, setNote] = useState(''), [ship, setShip] = useState(true), [credit, setCredit] = useState(true), [busy, setBusy] = useState(false), d = deepById.get(nearest)
  useEffect(() => { sim.hide = !ship; sim.fov = 48; if (!ship) set({ view: 'chase' }) }, [ship, set])
  useEffect(() => () => { sim.hide = false; orbit.yaw = orbit.pitch = 0; orbit.zoom = 1 }, [])
  useEffect(() => { if (!note) return; const t = setTimeout(() => setNote(''), 5000); return () => clearTimeout(t) }, [note])
  const take = async () => { setBusy(true); try { setNote(`Saved ${await pilot.shoot!(credit)}`) } catch { setNote("Couldn't save the picture. Try again.") } setBusy(false) }
  useEffect(() => { const k = (e: KeyboardEvent) => { if (e.code === 'Enter' && !e.repeat && !/BUTTON|INPUT/.test((e.target as HTMLElement).tagName)) void take() }; addEventListener('keydown', k); return () => removeEventListener('keydown', k) })
  return (
    <div className="photo" role="group" aria-label="Photo mode" onClick={(e) => { if (e.detail > 0) (e.target as HTMLElement).closest<HTMLElement>('button,label')?.blur() }}>
      <p role="status">{note || 'Drag to look around, scroll to zoom'}</p>
      <label className="check"><input type="checkbox" checked={ship} onChange={(e) => setShip(e.target.checked)} />Shuttle</label>
      {d && <label className="check"><input type="checkbox" checked={credit} onChange={(e) => setCredit(e.target.checked)} />Photo credit</label>}
      <button className="btn go" disabled={busy} onClick={take}>Take photo</button>
      <button className="btn" onClick={() => set({ photo: false })}>Exit</button>
    </div>
  )
}
