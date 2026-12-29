import { useEffect, useMemo, useRef, useState } from 'react'
import { useFrame } from '@react-three/fiber'
import * as THREE from 'three'
import { PLANETS, UNIT_KM, byId } from '../bodies'
import { get, type Results } from '../api'
import { radius } from '../ephemeris'
import { sim } from '../sim'
import { useStore } from '../store'

/** Built in metres around the pilot's eyes, then scaled to the scene. */
const M = 0.2, V3 = THREE.Vector3, D = Math.PI / 180
const FONT = '"Saira Variable",sans-serif', GREEN = '#7dffb0', CYAN = '#7cd3ff', AMBER = '#ffc163', INK = '#eaf6ff', DIM = '#8aa5b8'

/** One flat facet of the window frame, with a rounded opening cut out of it. */
function facet(a0: number, a1: number) {
  const lo = (a: number) => new V3(Math.sin(a) * 0.98, -0.3, -Math.cos(a) * 0.98), hi = (a: number) => new V3(Math.sin(a) * 0.7, 0.46, -Math.cos(a) * 0.7)
  const p = [lo(a0), lo(a1), hi(a1), hi(a0)], x = p[1].clone().sub(p[0]).normalize(), z = x.clone().cross(p[3].clone().sub(p[0])).normalize(), y = z.clone().cross(x)
  const flat = p.map((q) => { const d = q.clone().sub(p[0]); return new THREE.Vector2(d.dot(x), d.dot(y)) }), mid = flat.reduce((s, q) => s.add(q), new THREE.Vector2()).divideScalar(4)
  const shape = new THREE.Shape(flat), inner = flat.map((q, i) => { const sx = q.x < mid.x ? 1 : -1; return new THREE.Vector2(q.x + sx * 0.052, q.y + (i < 2 ? 0.075 : -0.095)) })
  const hole = new THREE.Path(), r = 0.05
  inner.forEach((q, i) => {
    const a = inner[(i + 3) % 4].clone().sub(q).setLength(r).add(q), b = inner[(i + 1) % 4].clone().sub(q).setLength(r).add(q)
    if (i) hole.lineTo(a.x, a.y); else hole.moveTo(a.x, a.y)
    hole.quadraticCurveTo(q.x, q.y, b.x, b.y)
  })
  hole.closePath(); shape.holes.push(hole)
  const g = new THREE.ExtrudeGeometry(shape, { depth: 0.045, bevelEnabled: true, bevelSize: 0.006, bevelThickness: 0.008, bevelSegments: 3, curveSegments: 10 })
  g.translate(0, 0, -0.05); g.applyMatrix4(new THREE.Matrix4().makeBasis(x, y, z).setPosition(p[0]))
  return g
}
function canvas(w: number, h: number) {
  const c = document.createElement('canvas'); c.width = w; c.height = h
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8
  return { g: c.getContext('2d')!, t, w, h }
}
/** Painted panel faces: outlines, labels and screws, as on the real flight deck. */
function face(w: number, h: number, names: string[], cols: number) {
  const c = canvas(w, h), g = c.g; g.fillStyle = '#565c60'; g.fillRect(0, 0, w, h)
  const cw = w / cols, rows = Math.ceil(names.length / cols), ch = h / rows
  names.forEach((n, i) => {
    const x = (i % cols) * cw, y = Math.floor(i / cols) * ch
    g.strokeStyle = 'rgba(232,238,240,.6)'; g.lineWidth = 2; g.strokeRect(x + 7, y + 7, cw - 14, ch - 14)
    g.fillStyle = '#565c60'; g.font = `600 17px ${FONT}`; const tw = g.measureText(n).width; g.fillRect(x + cw / 2 - tw / 2 - 5, y, tw + 10, 18)
    g.fillStyle = '#eef2f3'; g.textAlign = 'center'; g.fillText(n, x + cw / 2, y + 15)
    for (const [a, b] of [[14, 24], [cw - 14, 24], [14, ch - 15], [cw - 14, ch - 15]]) { g.fillStyle = '#33383b'; g.beginPath(); g.arc(x + a, y + b, 3.4, 0, 7); g.fill() }
  })
  c.t.needsUpdate = true; return c.t
}
const km = (v: number) => (v >= 1e7 ? `${(v / 1e6).toLocaleString('en-US', { maximumFractionDigits: 0 })} million km` : `${Number(v.toPrecision(3)).toLocaleString('en-US')} km`)
const nameOf = (id: string) => (id === 'sun' ? 'Sun' : id === 'belt' ? 'Asteroid belt' : byId.get(id)!.name)

/** Flight deck. Every display reads live flight state, and the centre one shows real results from the backend. */
export function Cockpit() {
  const group = useRef<THREE.Group>(null!), stick = useRef<THREE.Group>(null!), lever = useRef<THREE.Group>(null!), [res, setRes] = useState<Results | null>(null), n = useRef(0), last = useRef(0)
  useEffect(() => { get<Results>('/api/results').then(setRes, () => {}) }, [])
  const o = useMemo(() => {
    const deg = [-96, -63, -31, 0, 31, 63, 96].map((a) => a * D), frames = deg.slice(1).map((b, i) => facet(deg[i], b))
    const toggles: THREE.Matrix4[] = [], m = new THREE.Matrix4(), q = new THREE.Quaternion()
    const put = (x: number, y: number, z: number, tilt: number, up: boolean) => toggles.push(m.compose(new V3(x, y, z), q.setFromAxisAngle(new V3(1, 0, 0), tilt + (up ? 0.42 : -0.42)), new V3(1, 1, 1)).clone())
    for (let i = 0; i < 44; i++) if (i % 11 !== 10) put(-0.86 + i * 0.04, 0.545, -0.36 + (i % 2) * 0.09, Math.PI / 2 + 0.25, i % 3 !== 0)
    const tog = new THREE.InstancedMesh(new THREE.CapsuleGeometry(0.0045, 0.02, 4, 10), new THREE.MeshStandardMaterial({ color: '#d9dcde', metalness: 0.9, roughness: 0.25 }), toggles.length); toggles.forEach((t, i) => tog.setMatrixAt(i, t))
    const keys = new THREE.InstancedMesh(new THREE.BoxGeometry(0.017, 0.012, 0.006), new THREE.MeshStandardMaterial({ roughness: 0.45 }), 60), col = new THREE.Color()
    for (let i = 0; i < 60; i++) { keys.setMatrixAt(i, m.makeTranslation(-0.69 + (i % 30) * 0.0476, 0.172 - Math.floor(i / 30) * 0.021, 0.006)); keys.setColorAt(i, col.set((i * 7) % 19 === 0 ? '#c98a2b' : (i * 5) % 23 === 0 ? '#3f7fae' : '#2d3235')) }
    return {
      frames, tog, keys, mfd: Array.from({ length: 5 }, () => canvas(512, 512)), hud: canvas(512, 512),
      wall: new THREE.MeshStandardMaterial({ color: '#7d8488', roughness: 0.82, metalness: 0.05, side: THREE.DoubleSide }), dark: new THREE.MeshStandardMaterial({ color: '#141619', roughness: 0.92 }),
      trim: new THREE.MeshStandardMaterial({ color: '#23272a', roughness: 0.5, metalness: 0.35 }), panel: new THREE.MeshStandardMaterial({ color: '#4d5457', roughness: 0.7 }),
      over: new THREE.MeshStandardMaterial({ roughness: 0.75, map: face(1024, 400, ['LIGHTS', 'FUEL CELL', 'COOLING', 'CABIN AIR', 'RADIO', 'HEATERS', 'THRUSTERS', 'COMPUTERS'], 4) }),
      glass: new THREE.MeshPhysicalMaterial({ color: '#cfe6ff', transparent: true, opacity: 0.055, roughness: 0.03, metalness: 0, envMapIntensity: 2.2, side: THREE.DoubleSide, depthWrite: false }),
      rubber: new THREE.MeshStandardMaterial({ color: '#0c0d0f', roughness: 0.6 }),
    }
  }, [])
  useFrame(({ clock }) => {
    group.current.quaternion.copy(sim.quat)
    const j = sim.jet
    stick.current.rotation.set(-0.1 - j.pitch * 0.35, 0, -j.yaw * 0.35 - j.roll * 0.12); lever.current.rotation.x = 0.5 - (sim.autopilot ? 1 : sim.throttle) * 1.0
    if (clock.elapsedTime - last.current < 0.045) return // one display per tick keeps this cheap
    last.current = clock.elapsedTime; const i = n.current = (n.current + 1) % 6
    const fwd = new V3(0, 0, -1).applyQuaternion(sim.quat), up = new V3(0, 1, 0).applyQuaternion(sim.quat), right = new V3(1, 0, 0).applyQuaternion(sim.quat)
    const pitch = Math.asin(THREE.MathUtils.clamp(fwd.y, -1, 1)) / D, roll = Math.atan2(-right.y, up.y) / D, head = ((Math.atan2(fwd.x, -fwd.z) / D) + 360) % 360
    const st = useStore.getState(), real = st.scale === 'true', id = st.target ?? sim.nearest, R = radius(id, real), dist = sim.pos.distanceTo(sim.bodies.get(id) ?? sim.pos) - R
    if (i === 5) return hudGlass(o.hud, pitch, roll, head)
    const { g, t } = o.mfd[i]
    g.setTransform(1, 0, 0, 1, 0, 0); g.fillStyle = '#020508'; g.fillRect(0, 0, 512, 512); g.textAlign = 'left'
    const title = (s: string) => { g.fillStyle = CYAN; g.font = `600 30px ${FONT}`; g.fillText(s, 28, 50); g.strokeStyle = '#214257'; g.lineWidth = 2; g.beginPath(); g.moveTo(28, 66); g.lineTo(484, 66); g.stroke() }
    const row = (y: number, a: string, b: string, c = INK) => { g.fillStyle = DIM; g.font = `400 29px ${FONT}`; g.fillText(a, 28, y); g.fillStyle = c; g.font = `600 33px ${FONT}`; g.textAlign = 'right'; g.fillText(b, 484, y); g.textAlign = 'left' }
    if (i === 0) { // attitude ball, measured against the plane of the planets
      g.save(); g.beginPath(); g.arc(256, 262, 190, 0, 7); g.clip(); g.translate(256, 262); g.rotate(-roll * D)
      const y0 = pitch * 5; g.fillStyle = '#2b6ea8'; g.fillRect(-300, -900 + y0, 600, 900); g.fillStyle = '#2a2320'; g.fillRect(-300, y0, 600, 900); g.strokeStyle = g.fillStyle = '#fff'; g.lineWidth = 3
      g.beginPath(); g.moveTo(-300, y0); g.lineTo(300, y0); g.stroke(); g.lineWidth = 2; g.font = `500 21px ${FONT}`; g.textAlign = 'center'
      for (let a = -90; a <= 90; a += 10) if (a) { const w = a % 30 ? 34 : 70, y = y0 - a * 5; g.beginPath(); g.moveTo(-w, y); g.lineTo(w, y); g.stroke(); if (a % 30 === 0) g.fillText(String(Math.abs(a)), w + 24, y + 7) }
      g.restore(); g.strokeStyle = '#5d7486'; g.lineWidth = 6; g.beginPath(); g.arc(256, 262, 192, 0, 7); g.stroke(); g.strokeStyle = AMBER; g.lineWidth = 6; g.beginPath(); g.moveTo(176, 262); g.lineTo(226, 262); g.lineTo(240, 278); g.moveTo(336, 262); g.lineTo(286, 262); g.lineTo(272, 278); g.stroke()
      g.fillStyle = INK; g.font = `600 27px ${FONT}`; g.fillText(`Heading ${Math.round(head)}°`, 28, 40); g.textAlign = 'right'; g.fillText(`Pitch ${Math.round(pitch)}°`, 484, 40)
    } else if (i === 1) { // plan view of the real planet directions
      title('Planet map'); const C = 276, sc = (r: number) => 34 + Math.log2(1 + r) * 36.5
      PLANETS.forEach((b) => { const p = sim.bodies.get(b.id)!, r = sc(sim.sky.au.get(b.id) ?? b.au), a = Math.atan2(p.z, p.x); g.strokeStyle = '#17303f'; g.lineWidth = 2; g.beginPath(); g.arc(256, C + 10, r, 0, 7); g.stroke(); g.fillStyle = b.id === id ? AMBER : '#9fc6de'; g.beginPath(); g.arc(256 + Math.cos(a) * r, C + 10 + Math.sin(a) * r, b.id === id ? 9 : 6, 0, 7); g.fill() })
      g.fillStyle = '#ffd27a'; g.beginPath(); g.arc(256, C + 10, 10, 0, 7); g.fill(); g.fillStyle = DIM; g.font = `400 24px ${FONT}`; g.fillText(new Date(sim.ms).toISOString().slice(0, 16).replace('T', ' ') + ' UTC', 28, 494)
    } else if (i === 2) {
      title('PR-AUC on test events')
      if (!res) row(130, 'Waiting for backend', '')
      else { res.models.slice(0, 4).forEach((m, k) => { const v = m.metrics.pr_auc.mean, y = 122 + k * 88; row(y, { rule: 'Rule (main alert)', mlp: 'Neural network', xgb: 'XGBoost', quantum: 'Quantum (exp.)' }[m.key]!, v.toFixed(3), m.key === 'rule' ? GREEN : INK); g.fillStyle = '#12222c'; g.fillRect(28, y + 14, 456, 12); g.fillStyle = m.key === 'rule' ? '#3987e5' : m.key === 'quantum' ? '#9085e9' : '#199e70'; g.fillRect(28, y + 14, 456 * v, 12) }); g.fillStyle = DIM; g.font = `400 25px ${FONT}`; g.fillText('Real ESA close approaches', 28, 488) }
    } else if (i === 3) {
      title(st.target ? 'Autopilot target' : 'Nearest body'); row(130, 'Body', nameOf(id), AMBER); row(196, 'Distance', real ? km(dist * UNIT_KM) : `${(dist / R).toFixed(1)} radii`)
      if (real) row(262, 'Speed', `${km(sim.speed * UNIT_KM).replace(' km', '')} km/s`)
      if (st.target) { row(328, 'Trip', `${Math.round(sim.autopilot * 100)}%`); g.fillStyle = '#12222c'; g.fillRect(28, 350, 456, 14); g.fillStyle = AMBER; g.fillRect(28, 350, 456 * sim.autopilot, 14) }
      g.fillStyle = DIM; g.font = `400 25px ${FONT}`; g.fillText(real ? 'True scale' : 'Cinematic scale, compressed', 28, 488)
    } else {
      title('Engines'); const v = sim.autopilot ? 1 : sim.throttle; row(122, 'Throttle', `${Math.round(v * 100)}%`); g.fillStyle = '#12222c'; g.fillRect(28, 140, 456, 16); g.fillStyle = sim.boost || sim.warp > 0.1 ? AMBER : CYAN; g.fillRect(28, 140, 456 * v, 16)
      row(212, 'Sci-fi boost', sim.boost || sim.warp > 0.1 ? 'On' : 'Off', sim.boost || sim.warp > 0.1 ? AMBER : INK); g.fillStyle = DIM; g.font = `400 29px ${FONT}`; g.fillText('Thrusters', 28, 278)
      const L = (x: number, y: number, s: string, on: boolean) => { g.fillStyle = on ? GREEN : '#10202a'; g.fillRect(x, y, 142, 58); g.fillStyle = on ? '#04130a' : DIM; g.font = `600 25px ${FONT}`; g.textAlign = 'center'; g.fillText(s, x + 71, y + 38); g.textAlign = 'left' }
      L(28, 300, 'Yaw', Math.abs(j.yaw) > 0.06); L(185, 300, 'Pitch', Math.abs(j.pitch) > 0.06); L(342, 300, 'Roll', Math.abs(j.roll) > 0.06); L(28, 376, 'Brake', j.brake > 0)
    }
    t.needsUpdate = true
  }, -4)
  return (
    <group ref={group} scale={M}>
      {o.frames.map((g, i) => <mesh key={i} geometry={g} material={o.wall} castShadow receiveShadow />)}
      {/* cabin shell, so sunlight only enters through the windows */}
      <mesh material={o.wall} position={[0, 0.05, 0.5]} castShadow><cylinderGeometry args={[1.0, 1.0, 1.7, 40, 1, true, -Math.PI / 2 - 0.12, Math.PI + 0.24]} /></mesh>
      <mesh material={o.dark} position={[0, -0.8, 0.2]} rotation={[-Math.PI / 2, 0, 0]} castShadow><circleGeometry args={[1.7, 40]} /></mesh>
      <mesh material={o.wall} position={[0, 0.62, 0.35]} rotation={[Math.PI / 2, 0, 0]} castShadow><circleGeometry args={[1.45, 40]} /></mesh>
      <mesh material={o.over} position={[0, 0.555, -0.3]} rotation={[Math.PI / 2 + 0.25, 0, 0]} receiveShadow castShadow><boxGeometry args={[1.86, 0.36, 0.05]} /></mesh>
      <primitive object={o.tog} />
      {/* glareshield: a soft black hood over the displays */}
      <mesh material={o.dark} position={[0, -0.305, -0.5]} scale={[1, 0.075, 0.42]} castShadow receiveShadow><cylinderGeometry args={[0.98, 0.98, 1, 64, 1, false, Math.PI / 2, Math.PI]} /></mesh>
      <group position={[0, -0.5, -0.7]} rotation={[-0.38, 0, 0]}>
        <mesh material={o.panel} position={[0, 0.0, -0.02]} receiveShadow castShadow><boxGeometry args={[1.84, 0.48, 0.04]} /></mesh>
        <primitive object={o.keys} />
        {o.mfd.map((s, i) => (
          <group key={i} position={[(i - 2) * 0.262, 0.012, 0]}>
            <mesh material={o.trim} castShadow receiveShadow><boxGeometry args={[0.25, 0.25, 0.022]} /></mesh>
            <mesh position={[0, 0, 0.0118]}><planeGeometry args={[0.208, 0.208]} /><meshBasicMaterial map={s.t} toneMapped={false} color="#d8d8d8" /></mesh>
            {[-2, -1, 0, 1, 2].map((k) => <mesh key={k} material={o.rubber} position={[k * 0.036, -0.1145, 0.013]}><boxGeometry args={[0.022, 0.009, 0.006]} /></mesh>)}
          </group>
        ))}
      </group>
      {/* head-up display glass */}
      <group position={[0, -0.13, -0.66]} rotation={[-0.12, 0, 0]}>
        <mesh material={o.glass}><planeGeometry args={[0.25, 0.23]} /></mesh>
        <mesh position={[0, 0, 0.001]} renderOrder={8}><planeGeometry args={[0.23, 0.23]} /><meshBasicMaterial map={o.hud.t} transparent blending={THREE.AdditiveBlending} depthWrite={false} toneMapped={false} /></mesh>
        {[-1, 1].map((s) => <mesh key={s} material={o.trim} position={[s * 0.128, -0.02, 0]}><boxGeometry args={[0.007, 0.25, 0.012]} /></mesh>)}
      </group>
      <mesh material={o.panel} position={[0, -0.72, -0.28]} castShadow receiveShadow><boxGeometry args={[0.34, 0.2, 0.6]} /></mesh>
      <group ref={stick} position={[0.08, -0.62, -0.42]}>
        <mesh material={o.trim} position={[0, 0.03, 0]}><cylinderGeometry args={[0.012, 0.03, 0.07, 24]} /></mesh>
        <mesh material={o.rubber} position={[0, 0.12, 0]} castShadow><capsuleGeometry args={[0.02, 0.09, 8, 20]} /></mesh>
        <mesh position={[0, 0.18, 0.016]}><sphereGeometry args={[0.007, 16, 12]} /><meshStandardMaterial color="#b3261e" roughness={0.4} /></mesh>
      </group>
      <group ref={lever} position={[-0.09, -0.62, -0.42]}>
        <mesh material={o.trim} position={[0, 0.05, 0]}><boxGeometry args={[0.014, 0.11, 0.014]} /></mesh>
        <mesh material={o.rubber} position={[0, 0.115, 0]} rotation={[0, 0, Math.PI / 2]} castShadow><capsuleGeometry args={[0.016, 0.05, 8, 16]} /></mesh>
      </group>
      <pointLight position={[0, 0.4, -0.1]} intensity={0.05} distance={0.6} decay={2} color="#ffeeda" />
      <pointLight position={[0, -0.33, -0.42]} intensity={0.0045} distance={0.25} decay={2} color="#9fd0ff" />
    </group>
  )
}
function hudGlass(c: ReturnType<typeof canvas>, pitch: number, roll: number, head: number) {
  const g = c.g; g.setTransform(1, 0, 0, 1, 0, 0); g.fillStyle = '#000'; g.fillRect(0, 0, 512, 512); g.strokeStyle = g.fillStyle = '#4dff9a'; g.lineWidth = 3; g.font = `500 24px ${FONT}`; g.textAlign = 'center'
  g.save(); g.beginPath(); g.rect(60, 90, 392, 330); g.clip(); g.translate(256, 256); g.rotate(-roll * D)
  for (let a = -90; a <= 90; a += 10) { const y = (pitch - a) * 13; if (Math.abs(y) > 230) continue; g.setLineDash(a < 0 ? [14, 9] : []); g.beginPath(); g.moveTo(-120, y); g.lineTo(-46, y); g.moveTo(46, y); g.lineTo(120, y); g.stroke(); g.fillText(String(Math.abs(a)), 144, y + 8) }
  g.restore(); g.setLineDash([]); g.beginPath(); g.arc(256, 256, 13, 0, 7); g.moveTo(222, 256); g.lineTo(243, 256); g.moveTo(269, 256); g.lineTo(290, 256); g.moveTo(256, 243); g.lineTo(256, 228); g.stroke()
  for (let k = -20; k <= 20; k += 5) { const h = Math.round(head / 5) * 5 + k, x = 256 + (h - head) * 9.5; if (x < 70 || x > 442) continue; g.beginPath(); g.moveTo(x, 62); g.lineTo(x, h % 10 ? 70 : 76); g.stroke(); if (h % 10 === 0) g.fillText(String((h + 360) % 360), x, 50) }
  c.t.needsUpdate = true
}
