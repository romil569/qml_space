import { useEffect, useRef, useState } from 'react'
import { DEEP, type Deep } from '../deep'
import { flyTo } from '../scene/fly'
import { useStore } from '../store'
import { Shell } from './Bits'

const Chevron = ({ back }: { back?: boolean }) => <svg viewBox="0 0 20 20" aria-hidden><path d={back ? 'M13 3L6 10l7 7' : 'M7 3l7 7-7 7'} /></svg>
export const Licence = ({ d }: { d: Deep }) => d.licence === 'cc' ? <a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noreferrer">CC BY 4.0</a> : <a href="https://www.nasa.gov/nasa-brand-center/images-and-media/" target="_blank" rel="noreferrer">NASA media guidelines</a>

export function Gallery({ onClose }: { onClose?: () => void }) {
  const [at, setAt] = useState<number | null>(null)
  return (
    <Shell title="Space Gallery" size="full gallery" onClose={onClose} sub="The original photos behind the deep-space places. Pick one to see it full screen.">
      {(['Nebulae', 'Galaxies', 'Deep fields'] as const).map((g) => (
        <section key={g}><h3>{g}</h3>
          <ul className="shots">{DEEP.map((d, i) => d.group === g && <li key={d.id}><button onClick={() => setAt(i)}><img src={`/gallery/${d.id}_s.webp`} width={480} height={320} loading="lazy" alt="" /><b>{d.name}</b><span>{d.telescope}</span></button></li>)}</ul>
        </section>
      ))}
      <p className="note">NASA, ESA and the photographers did not make, review or endorse this project.</p>
      {at !== null && <Viewer i={at} go={setAt} />}
    </Shell>
  )
}

function Viewer({ i, go }: { i: number; go: (i: number | null) => void }) {
  const d = DEEP[i], flat = useStore((s) => s.flat), set = useStore((s) => s.set), ref = useRef<HTMLDialogElement>(null), x0 = useRef(0), [ready, setReady] = useState('')
  const step = (n: number) => go((i + n + DEEP.length) % DEEP.length)
  useEffect(() => { const e = ref.current!; if (!e.open) e.showModal() }, [])
  return (
    <dialog ref={ref} className="viewer" aria-label={d.name} onClose={() => go(null)}
      onKeyDown={(e) => { e.stopPropagation(); if (e.key === 'ArrowRight') step(1); if (e.key === 'ArrowLeft') step(-1) }}
      onPointerDown={(e) => { x0.current = e.clientX }} onPointerUp={(e) => { const m = e.clientX - x0.current; if (e.pointerType === 'touch' && Math.abs(m) > 60) step(m < 0 ? 1 : -1) }}>
      <img key={d.id} className="blur" src={`/gallery/${d.id}_s.webp`} alt="" aria-hidden />
      <img key={`${d.id}-full`} className={ready === d.id ? 'full on' : 'full'} src={`/gallery/${d.id}.webp`} width={d.size[0]} height={d.size[1]} onLoad={() => setReady(d.id)} alt={`${d.name}, photographed by ${d.telescope}. ${d.about}`} draggable={false} />
      <button className="icon close" aria-label="Close photo" onClick={() => ref.current!.close()}><svg viewBox="0 0 20 20" aria-hidden><path d="M4 4l12 12M16 4L4 16" /></svg></button>
      <button className="icon prev" aria-label="Previous photo" onClick={() => step(-1)}><Chevron back /></button>
      <button className="icon next" aria-label="Next photo" onClick={() => step(1)}><Chevron /></button>
      <div className="cap">
        <div><h2>{d.name}</h2><p>{d.about}</p><p className="fine">{d.telescope}. {d.colour}</p>
          <p className="fine">Credit: {d.credit}. <Licence d={d} />. Resized for this app.</p></div>
        <div className="do"><a className="btn" href={d.source} target="_blank" rel="noreferrer">Open the source page</a>{!flat && <button className="btn go" onClick={() => { ref.current!.close(); set({ panel: 'none', eventId: null }); flyTo(d.id) }}>Fly there</button>}</div>
      </div>
    </dialog>
  )
}
