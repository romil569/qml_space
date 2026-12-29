import { useEffect, useMemo, useRef, useState } from 'react'
import { useFrame } from '@react-three/fiber'
import * as THREE from 'three'
import { byId } from '../bodies'
import { get, type Results } from '../api'
import { sim } from '../sim'
import { useStore } from '../store'

function panel(w: number, h: number, holes: [number, number, number, number][]) {
  const s = new THREE.Shape([new THREE.Vector2(-w / 2, -h / 2), new THREE.Vector2(w / 2, -h / 2), new THREE.Vector2(w / 2, h / 2), new THREE.Vector2(-w / 2, h / 2)])
  for (const [x, y, a, b] of holes) {
    const r = 0.012, p = new THREE.Path(), l = x - a / 2, R = x + a / 2, B = y - b / 2, t = y + b / 2
    p.moveTo(l + r, B); p.lineTo(R - r, B); p.quadraticCurveTo(R, B, R, B + r); p.lineTo(R, t - r); p.quadraticCurveTo(R, t, R - r, t)
    p.lineTo(l + r, t); p.quadraticCurveTo(l, t, l, t - r); p.lineTo(l, B + r); p.quadraticCurveTo(l, B, l + r, B); s.holes.push(p)
  }
  return new THREE.ExtrudeGeometry(s, { depth: 0.012, bevelEnabled: true, bevelSize: 0.002, bevelThickness: 0.002, bevelSegments: 2 })
}
function screen() {
  const c = document.createElement('canvas'); c.width = 512; c.height = 300
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8
  return { g: c.getContext('2d')!, t }
}

/** Flight deck shown in cockpit view. The centre screen shows real results from the backend. */
export function Cockpit() {
  const group = useRef<THREE.Group>(null!), [res, setRes] = useState<Results | null>(null), last = useRef(0)
  useEffect(() => { get<Results>('/api/results').then(setRes, () => {}) }, [])
  const { front, side, screens, shell, trim, keys } = useMemo(() => {
    const keys = new THREE.InstancedMesh(new THREE.BoxGeometry(0.0034, 0.0034, 0.002), new THREE.MeshStandardMaterial({ roughness: 0.5 }), 150)
    const m = new THREE.Matrix4(), col = new THREE.Color()
    for (let i = 0; i < 150; i++) {
      const c = i % 50, r = Math.floor(i / 50); m.makeTranslation(-0.196 + c * 0.008, 0.03 + r * 0.0075, 0.001); keys.setMatrixAt(i, m)
      keys.setColorAt(i, col.set((i * 7) % 23 === 0 ? '#ffb454' : (i * 5) % 17 === 0 ? '#7cc4ff' : '#59616b'))
    }
    return {
      front: panel(0.236, 0.2, [[-0.057, 0.012, 0.1, 0.108], [0.057, 0.012, 0.1, 0.108]]), side: panel(0.2, 0.2, [[0, 0.012, 0.15, 0.108]]),
      screens: [screen(), screen(), screen()], keys,
      shell: new THREE.MeshStandardMaterial({ color: '#3a414a', roughness: 0.72, metalness: 0.15 }), trim: new THREE.MeshStandardMaterial({ color: '#15191f', roughness: 0.6, metalness: 0.3 }),
    }
  }, [])
  useFrame(({ camera, clock }) => {
    group.current.position.copy(camera.position); group.current.quaternion.copy(camera.quaternion)
    if (clock.elapsedTime - last.current < 0.2) return
    last.current = clock.elapsedTime
    const near = byId.get(sim.nearest)!, target = useStore.getState().target
    const draw = (i: number, title: string, fn: (g: CanvasRenderingContext2D) => void) => {
      const { g, t } = screens[i]
      g.fillStyle = '#03101b'; g.fillRect(0, 0, 512, 300); g.strokeStyle = '#27506e'; g.lineWidth = 3; g.strokeRect(6, 6, 500, 288)
      g.fillStyle = '#8fd3ff'; g.font = '600 26px "Saira Variable",sans-serif'; g.fillText(title, 26, 44); fn(g); t.needsUpdate = true
    }
    const row = (g: CanvasRenderingContext2D, y: number, a: string, b: string) => { g.fillStyle = '#9db4c6'; g.font = '400 27px "Saira Variable",sans-serif'; g.fillText(a, 26, y); g.fillStyle = '#eef7ff'; g.font = '600 30px "Saira Variable",sans-serif'; g.textAlign = 'right'; g.fillText(b, 486, y); g.textAlign = 'left' }
    draw(0, 'Navigation', (g) => {
      row(g, 105, 'Nearest', near.name); row(g, 160, 'Autopilot', target ? 'On' : 'Off'); row(g, 215, 'Heading for', target ? byId.get(target)?.name ?? (target === 'sun' ? 'Sun' : 'Asteroid belt') : 'Manual')
    })
    draw(1, 'PR-AUC on test events', (g) => {
      if (!res) return row(g, 120, 'Waiting for backend', '')
      res.models.slice(0, 4).forEach((m, i) => row(g, 96 + i * 50, { rule: 'Rule (main alert)', mlp: 'Neural network', xgb: 'XGBoost', quantum: 'Quantum (experimental)' }[m.key]!, m.metrics.pr_auc.mean.toFixed(3)))
    })
    draw(2, 'Engines', (g) => {
      const v = target ? 1 : sim.throttle
      row(g, 105, 'Throttle', `${Math.round(v * 100)}%`); g.fillStyle = '#12324a'; g.fillRect(26, 130, 460, 22); g.fillStyle = sim.boost ? '#ffb454' : '#5fb8f5'; g.fillRect(26, 130, 460 * v, 22)
      row(g, 215, 'Boost', sim.boost ? 'On' : 'Off')
    })
  }, -4)
  return (
    <group ref={group}>
      <mesh geometry={front} material={shell} position={[0, 0, -0.2]} />
      <mesh geometry={side} material={shell} position={[-0.198, 0, -0.142]} rotation={[0, 0.66, 0]} />
      <mesh geometry={side} material={shell} position={[0.198, 0, -0.142]} rotation={[0, -0.66, 0]} />
      <group position={[0, -0.076, -0.158]} rotation={[-0.85, 0, 0]}>
        <mesh material={shell} position={[0, 0, -0.004]}><boxGeometry args={[0.42, 0.11, 0.006]} /></mesh>
        <primitive object={keys} />
        {screens.map((s, i) => (
          <group key={i} position={[(i - 1) * 0.094, -0.006, 0.002]}>
            <mesh material={trim} position={[0, 0, -0.001]}><boxGeometry args={[0.09, 0.056, 0.004]} /></mesh>
            <mesh position={[0, 0, 0.0016]}><planeGeometry args={[0.084, 0.0492]} /><meshBasicMaterial map={s.t} toneMapped={false} /></mesh>
          </group>
        ))}
      </group>
      <mesh material={trim} position={[0, 0.105, -0.12]} rotation={[0.5, 0, 0]}><boxGeometry args={[0.46, 0.012, 0.16]} /></mesh>
      <pointLight position={[0, 0.05, -0.05]} intensity={0.012} distance={0.6} color="#a9cdf0" />
    </group>
  )
}
