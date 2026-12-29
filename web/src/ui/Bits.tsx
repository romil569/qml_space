import type { ReactNode } from 'react'
export const MODEL_COLOR: Record<string, string> = { rule: 'var(--rule)', mlp: 'var(--classic)', xgb: 'var(--classic)', quantum: 'var(--quantum)', original: 'var(--quantum)', quantum_old: 'var(--quantum)' }

/** Risk is stored as a power of ten. -30 is the dataset's floor, meaning no measurable risk. */
export function Risk({ v }: { v: number }) { return v <= -29.9 ? <>almost zero</> : <>10<sup>{v.toFixed(1).replace('-', '−')}</sup></> }
export function odds(v: number) {
  if (v <= -29.9) return 'no measurable risk'
  const n = Math.pow(10, -v), r = Number(n.toPrecision(2))
  if (r >= 1e12) return 'less than 1 in a trillion'
  const [d, u] = r >= 1e9 ? [1e9, ' billion'] : r >= 1e6 ? [1e6, ' million'] : [1, '']
  return `about 1 in ${(r / d).toLocaleString('en-US')}${u}`
}
export function Status({ error, retry, what }: { error?: boolean; retry: () => void; what: string }) {
  return error
    ? <div className="status" role="alert"><p>Couldn't load {what}. The backend isn't answering. Check that the window running <code>python -m api</code> is still open.</p><button className="btn" onClick={retry}>Try again</button></div>
    : <p className="status" role="status">Loading {what}…</p>
}
export function Shell({ title, sub, children, onClose, size = '' }: { title: string; sub?: ReactNode; children: ReactNode; onClose?: () => void; size?: string }) {
  return (
    <section className={`panel ${size}`} aria-label={title}>
      <header><div><h2>{title}</h2>{sub && <p>{sub}</p>}</div>{onClose && <button className="icon" onClick={onClose} aria-label={`Close ${title}`}><svg viewBox="0 0 20 20" aria-hidden><path d="M4 4l12 12M16 4L4 16" /></svg></button>}</header>
      <div className="body">{children}</div>
    </section>
  )
}
