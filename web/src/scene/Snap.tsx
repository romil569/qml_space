import { useEffect } from 'react'
import { addAfterEffect, useThree } from '@react-three/fiber'
import { deepById } from '../deep'
import { sim } from '../sim'
import { pilot } from './fly'

/** Copies the finished frame right after it is drawn, then saves it as a PNG. */
export function Snap() {
  const gl = useThree((s) => s.gl)
  useEffect(() => {
    let want: ((c: HTMLCanvasElement) => void) | null = null
    const off = addAfterEffect(() => {
      if (!want) return
      const c = document.createElement('canvas'), g = c.getContext('2d')!; c.width = gl.domElement.width; c.height = gl.domElement.height
      g.fillStyle = '#000'; g.fillRect(0, 0, c.width, c.height); g.drawImage(gl.domElement, 0, 0); want(c); want = null
    })
    pilot.shoot = async (credit) => {
      const c = await new Promise<HTMLCanvasElement>((r) => { want = r }), d = deepById.get(sim.nearest)
      if (credit && d) {
        const g = c.getContext('2d')!, s = Math.max(12, c.height / 72); g.font = `${s}px 'Saira Variable',sans-serif`; g.fillStyle = 'rgba(255,255,255,.82)'; g.shadowColor = '#000'; g.shadowBlur = s / 2
        const lines: string[] = ['']; for (const w of `Made from: ${d.name}. ${d.credit}${d.licence === 'cc' ? ' (CC BY 4.0)' : ''}. Changed for this app.`.split(' ')) { const l = lines.at(-1)!; if (g.measureText(`${l} ${w}`).width > c.width - s * 3) lines.push(w); else lines[lines.length - 1] = l ? `${l} ${w}` : w }
        lines.reverse().forEach((l, i) => g.fillText(l, s * 1.5, c.height - s * 1.5 - i * s * 1.4))
      }
      const b = await new Promise<Blob>((r, x) => c.toBlob((v) => (v ? r(v) : x(new Error('empty'))), 'image/png')), a = document.createElement('a'), t = new Date()
      a.download = `qml-space-${sim.nearest}-${t.toISOString().slice(0, 19).replace(/[T:]/g, '-')}.png`; a.href = URL.createObjectURL(b); a.click(); setTimeout(() => URL.revokeObjectURL(a.href), 20000)
      return a.download
    }
    return () => { off(); pilot.shoot = null }
  }, [gl])
  return null
}
