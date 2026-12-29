import { useEffect, useMemo, useRef, useState } from 'react'
import { useFrame } from '@react-three/fiber'
import * as THREE from 'three'
import { PLANETS, UNIT_KM, byId } from '../bodies'
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js'
import { get, type Results } from '../api'
import { deepById } from '../deep'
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
/** Layout measured from NASA photo KSC-99pp0441 of Atlantis: photo pixels to metres on the main panel. */
const PX = 0.00118, at = (x: number, y: number): [number, number] => [(x - 735) * PX, (575 - y) * PX]
/** Nine screens: [photo x, photo y, which display]. */
const SCREENS: [number, number, number][] = [[165, 553, 6], [347, 549, 0], [553, 480, 3], [548, 640, 1], [734, 558, 2], [911, 480, 5], [918, 640, 4], [1105, 541, 6], [1275, 535, 0]]
const GREY = '#7f8789'
type Item = [number, number]
/** A painted metal panel with outlines, screws, small print and blue fabric patches, w by h metres. */
function plate(w: number, h: number, seed: number, zones: [number, number, number, number, string][], patches: [number, number, number, number][] = [], base = GREY) {
  const S = 1150, c = canvas(Math.round(w * S), Math.round(h * S)), g = c.g, X = (x: number) => (x + w / 2) * S, Y = (y: number) => (h / 2 - y) * S
  let r = seed; const rnd = () => ((r = (r * 16807) % 2147483647) / 2147483647)
  g.fillStyle = base; g.fillRect(0, 0, c.w, c.h)
  for (let i = 0; i < c.w * c.h / 420; i++) { g.fillStyle = `rgba(${rnd() > 0.5 ? '255,255,250' : '20,24,26'},${rnd() * 0.06})`; g.fillRect(rnd() * c.w, rnd() * c.h, 1 + rnd() * 7, 1 + rnd() * 2) }
  for (const [x, y, zw, zh, name] of zones) {
    const a = X(x - zw / 2), b = Y(y + zh / 2), pw = zw * S, ph = zh * S
    g.strokeStyle = 'rgba(30,34,36,.75)'; g.lineWidth = 2.5; g.strokeRect(a, b, pw, ph); g.strokeStyle = 'rgba(255,255,255,.28)'; g.lineWidth = 1; g.strokeRect(a + 2.5, b + 2.5, pw - 5, ph - 5)
    for (const [p, q] of [[8, 8], [pw - 8, 8], [8, ph - 8], [pw - 8, ph - 8]]) { g.fillStyle = '#5b605f'; g.beginPath(); g.arc(a + p, b + q, 4, 0, 7); g.fill(); g.strokeStyle = '#2c3031'; g.lineWidth = 1.2; g.stroke() }
    if (name) { g.font = `600 13px ${FONT}`; g.textAlign = 'center'; const tw = g.measureText(name).width; g.strokeStyle = 'rgba(245,248,248,.8)'; g.lineWidth = 1.4; g.beginPath(); g.moveTo(a + 18, b + 15); g.lineTo(a + pw / 2 - tw / 2 - 5, b + 15); g.moveTo(a + pw / 2 + tw / 2 + 5, b + 15); g.lineTo(a + pw - 18, b + 15); g.stroke(); g.fillStyle = '#f3f6f6'; g.fillText(name, a + pw / 2, b + 19) }
  }
  for (const [x, y, pw, ph] of patches) { g.fillStyle = '#7fa9c9'; g.fillRect(X(x - pw / 2), Y(y + ph / 2), pw * S, ph * S); for (let i = 0; i < pw * ph * 9e5; i++) { g.fillStyle = `rgba(${rnd() > 0.5 ? '200,225,240' : '60,95,125'},.25)`; g.fillRect(X(x - pw / 2 + rnd() * pw), Y(y - ph / 2 + rnd() * ph), 2, 2) } }
  c.t.needsUpdate = true
  return new THREE.MeshStandardMaterial({ map: c.t, roughness: 0.62, metalness: 0.12 })
}
/** Keyboard caps, as on the real computer keypads. */
const KEYS = 'FAULT SUMM|SYS SUMM|MSG RESET|ACK|GPC/CRT|A|B|C|I/O RESET|D|E|F|ITEM|1|2|3|EXEC|4|5|6|OPS|7|8|9|SPEC|-|0|+|RESUME|CLEAR|.|PRO'.split('|')
function keypad() {
  const c = canvas(256, 512), g = c.g; g.fillStyle = '#1a1c1e'; g.fillRect(0, 0, 256, 512); g.textAlign = 'center'
  KEYS.forEach((k, i) => { const x = (i % 4) * 64, y = Math.floor(i / 4) * 64; g.fillStyle = '#2b2e31'; g.fillRect(x + 3, y + 3, 58, 58); g.fillStyle = '#3a3e42'; g.fillRect(x + 6, y + 5, 52, 48); g.fillStyle = '#eef1f1'; const w = k.split(' '); g.font = `600 ${k.length > 2 ? 14 : 26}px ${FONT}`; w.forEach((t, n) => g.fillText(t, x + 32, y + (w.length > 1 ? 26 + n * 16 : k.length > 2 ? 34 : 38))) })
  c.t.needsUpdate = true; return new THREE.MeshStandardMaterial({ map: c.t, roughness: 0.5 })
}
const metal = {
  steel: new THREE.MeshStandardMaterial({ color: '#c9ccca', metalness: 0.85, roughness: 0.32 }), copper: new THREE.MeshStandardMaterial({ color: '#8d5c49', metalness: 0.7, roughness: 0.42 }),
  knob: new THREE.MeshStandardMaterial({ color: '#8f9492', metalness: 0.25, roughness: 0.5 }), black: new THREE.MeshStandardMaterial({ color: '#1b1c1e', roughness: 0.5 }),
  brass: new THREE.MeshStandardMaterial({ color: '#b09a63', metalness: 0.75, roughness: 0.42 }), red: new THREE.MeshStandardMaterial({ color: '#a03038', roughness: 0.45 }),
}
const SHAPE = (() => {
  const box = (w: number, h: number, d: number, x: number, y: number, z: number) => new THREE.BoxGeometry(w, h, d).translate(x, y, z)
  return {
    guard: mergeGeometries([box(0.003, 0.03, 0.017, -0.0125, 0, 0.0085), box(0.003, 0.03, 0.017, 0.0125, 0, 0.0085), box(0.028, 0.003, 0.004, 0, 0.015, 0.002), box(0.028, 0.003, 0.004, 0, -0.015, 0.002)])!,
    lever: new THREE.CapsuleGeometry(0.0036, 0.017, 4, 10).translate(0, 0.012, 0).rotateX(Math.PI / 2),
    knob: mergeGeometries([new THREE.CylinderGeometry(0.0125, 0.0155, 0.012, 24).rotateX(Math.PI / 2).translate(0, 0, 0.006), box(0.008, 0.034, 0.011, 0, 0, 0.016)])!,
    push: box(0.02, 0.02, 0.008, 0, 0, 0.004), rim: mergeGeometries([box(0.028, 0.004, 0.006, 0, 0.012, 0.003), box(0.028, 0.004, 0.006, 0, -0.012, 0.003), box(0.004, 0.028, 0.006, -0.012, 0, 0.003), box(0.004, 0.028, 0.006, 0.012, 0, 0.003)])!,
    ring: new THREE.TorusGeometry(0.0085, 0.0022, 8, 20).translate(0, 0, 0.002),
  }
})()
/** Real 3D switches, knobs and buttons standing on a panel. */
function Controls({ sw = [], kn = [], pb = [], rings = [] }: { sw?: Item[]; kn?: Item[]; pb?: Item[]; rings?: Item[] }) {
  const parts = useMemo(() => {
    const m = new THREE.Matrix4(), q = new THREE.Quaternion(), one = new V3(1, 1, 1), X = new V3(1, 0, 0), Z = new V3(0, 0, 1)
    const make = (g: THREE.BufferGeometry, mat: THREE.Material, list: Item[], turn: (i: number) => THREE.Quaternion) => { const o = new THREE.InstancedMesh(g, mat, list.length); list.forEach(([x, y], i) => o.setMatrixAt(i, m.compose(new V3(x, y, 0), turn(i), one))); o.castShadow = o.receiveShadow = true; o.computeBoundingSphere(); return o }
    const none = () => q.identity(), h = (i: number) => (Math.sin(i * 91.7 + list0) * 43758.5) % 1, list0 = sw.length + kn.length * 3
    return [make(SHAPE.guard, metal.copper, sw, none), make(SHAPE.lever, metal.steel, sw, (i) => q.setFromAxisAngle(X, h(i) > 0 ? 0.5 : -0.5)), make(SHAPE.knob, metal.knob, kn, (i) => q.setFromAxisAngle(Z, Math.round(h(i) * 4) * 0.52)), make(SHAPE.push, metal.black, pb, none), make(SHAPE.rim, metal.copper, pb, none), make(SHAPE.ring, metal.red, rings, none)].filter((o) => o.count)
  }, []) // eslint-disable-line react-hooks/exhaustive-deps
  return <>{parts.map((o, i) => <primitive key={i} object={o} />)}</>
}
const row = (x0: number, x1: number, y: number, n: number): Item[] => Array.from({ length: n }, (_, i) => [n > 1 ? x0 + ((x1 - x0) * i) / (n - 1) : x0, y])
const P = (...a: [number, number][]) => a.map(([x, y]) => at(x, y) as Item)
const km = (v: number) => (v >= 1e7 ? `${(v / 1e6).toLocaleString('en-US', { maximumFractionDigits: 0 })} million km` : `${Number(v.toPrecision(3)).toLocaleString('en-US')} km`)
const nameOf = (id: string) => (id === 'sun' ? 'Sun' : id === 'belt' ? 'Asteroid belt' : (byId.get(id) ?? deepById.get(id))!.name)

/** Flight deck. Every display reads live flight state, and the centre one shows real results from the backend. */
export function Cockpit() {
  const group = useRef<THREE.Group>(null!), stick = useRef<THREE.Group>(null!), lever = useRef<THREE.Group>(null!), [res, setRes] = useState<Results | null>(null), n = useRef(0), last = useRef(0)
  useEffect(() => { get<Results>('/api/results').then(setRes, () => {}) }, [])
  const o = useMemo(() => {
    const deg = [-96, -63, -31, 0, 31, 63, 96].map((a) => a * D), frames = deg.slice(1).map((b, i) => facet(deg[i], b))
    return {
      frames, mfd: Array.from({ length: 7 }, () => canvas(512, 512)), hud: canvas(512, 512),
      wall: new THREE.MeshStandardMaterial({ color: '#b9b7ab', roughness: 0.85, side: THREE.DoubleSide }), frame: new THREE.MeshStandardMaterial({ color: '#2b2e31', roughness: 0.8, side: THREE.DoubleSide }),
      dark: new THREE.MeshStandardMaterial({ color: '#17181a', roughness: 0.92, side: THREE.DoubleSide }), trim: new THREE.MeshStandardMaterial({ color: '#33373a', roughness: 0.5, metalness: 0.35 }), bezel: new THREE.MeshStandardMaterial({ color: '#979c9a', roughness: 0.5, metalness: 0.2 }),
      main: plate(1.76, 0.44, 11, [[...at(255, 690), 0.44, 0.13, ''], [...at(170, 690), 0.215, 0.13, 'LANDING GEAR'], [...at(345, 690), 0.2, 0.13, 'STEERING'], [...at(734, 684), 0.21, 0.09, 'MAIN ENGINE STATUS'], [...at(1120, 680), 0.2, 0.13, 'LANDING GEAR'], [...at(1290, 680), 0.19, 0.13, 'STEERING'], [...at(732, 447), 0.2, 0.09, ''], [...at(255, 553), 0.45, 0.2, ''], [...at(1190, 540), 0.43, 0.2, '']], [[...at(715, 700), 0.04, 0.012]]),
      side: plate(0.5, 0.62, 23, [[0, 0.2, 0.44, 0.17, 'CABIN PRESSURE'], [0, 0.0, 0.44, 0.17, 'RADIO'], [0, -0.2, 0.44, 0.17, 'LIGHTS']], [[-0.14, 0.27, 0.09, 0.03], [0.15, -0.29, 0.08, 0.03]]),
      hood: plate(1.0, 0.075, 5, [[-0.36, 0, 0.26, 0.066, ''], [0.36, 0, 0.26, 0.066, '']], [-0.2, -0.12, -0.04, 0.05, 0.13, 0.21].map((x) => [x, 0.012, 0.046, 0.03])),
      console: plate(0.56, 0.34, 31, [[0, 0.085, 0.28, 0.15, 'DISPLAYS'], [0, -0.085, 0.28, 0.15, 'EVENT TIMER']], [[-0.03, -0.15, 0.03, 0.022], [0.05, -0.15, 0.03, 0.022]], '#b4b6b0'),
      over: plate(1.5, 0.46, 47, [[-0.53, 0.11, 0.4, 0.2, 'FUEL CELLS'], [-0.12, 0.11, 0.38, 0.2, 'COOLING LOOPS'], [0.3, 0.11, 0.4, 0.2, 'CABIN AIR'], [0.63, 0.11, 0.2, 0.2, ''], [-0.53, -0.11, 0.4, 0.2, 'COMPUTERS'], [-0.12, -0.11, 0.38, 0.2, 'THRUSTERS'], [0.3, -0.11, 0.4, 0.2, 'LIGHTS'], [0.63, -0.11, 0.2, 0.2, '']], [[-0.66, -0.06, 0.05, 0.035], [0.05, 0.05, 0.03, 0.05], [0.46, -0.16, 0.05, 0.05]]),
      keypad: keypad(),
      glass: new THREE.MeshPhysicalMaterial({ color: '#cfe6ff', transparent: true, opacity: 0.055, roughness: 0.03, metalness: 0, envMapIntensity: 2.2, side: THREE.DoubleSide, depthWrite: false }),
      rubber: new THREE.MeshStandardMaterial({ color: '#0c0d0f', roughness: 0.6 }),
    }
  }, [])
  useFrame(({ clock }) => {
    group.current.quaternion.copy(sim.quat)
    const j = sim.jet
    stick.current.rotation.set(-0.1 - j.pitch * 0.35, 0, -j.yaw * 0.35 - j.roll * 0.12); lever.current.rotation.x = 0.5 - (sim.autopilot ? 1 : sim.throttle) * 1.0
    if (clock.elapsedTime - last.current < 0.035) return // one display per tick keeps this cheap
    last.current = clock.elapsedTime; const i = n.current = (n.current + 1) % 8
    const fwd = new V3(0, 0, -1).applyQuaternion(sim.quat), up = new V3(0, 1, 0).applyQuaternion(sim.quat), right = new V3(1, 0, 0).applyQuaternion(sim.quat)
    const pitch = Math.asin(THREE.MathUtils.clamp(fwd.y, -1, 1)) / D, roll = Math.atan2(-right.y, up.y) / D, head = ((Math.atan2(fwd.x, -fwd.z) / D) + 360) % 360
    const st = useStore.getState(), real = st.scale === 'true', id = st.target ?? sim.nearest, R = radius(id, real), dist = sim.pos.distanceTo(sim.bodies.get(id) ?? sim.pos) - R
    if (i === 7) return hudGlass(o.hud, pitch, roll, head)
    const { g, t } = o.mfd[i]
    g.setTransform(1, 0, 0, 1, 0, 0); g.fillStyle = i === 1 || i === 4 ? '#0c1c46' : i === 0 || i === 6 ? '#020409' : '#04170f'; g.fillRect(0, 0, 512, 512); g.textAlign = 'left'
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
      title('F2 on unused events')
      if (!res) row(130, 'Waiting for backend', '')
      else { res.unused.models.slice(0, 4).forEach((m, k) => { const v = m.metrics.f2.mean, y = 122 + k * 88; row(y, { rule: 'Rule (main alert)', mlp: 'Neural network', xgb: 'XGBoost', quantum: 'Quantum (exp.)' }[m.key]!, v.toFixed(3), m.key === 'rule' ? GREEN : INK); g.fillStyle = '#12222c'; g.fillRect(28, y + 14, 456, 12); g.fillStyle = m.key === 'rule' ? '#3987e5' : m.key === 'quantum' ? '#9085e9' : '#199e70'; g.fillRect(28, y + 14, 456 * v, 12) }); g.fillStyle = DIM; g.font = `400 25px ${FONT}`; g.fillText('Real ESA close approaches', 28, 488) }
    } else if (i === 3) {
      title(st.target ? 'Autopilot target' : 'Nearest body'); row(130, 'Body', nameOf(id), AMBER); row(196, deepById.has(id) ? 'Artistic distance' : 'Distance', deepById.has(id) ? `${((dist + R) / (2 * R * deepById.get(id)!.aspect)).toFixed(1)} widths` : real ? km(dist * UNIT_KM) : `${(dist / R).toFixed(1)} radii`)
      if (real) row(262, 'Speed', `${km(sim.speed * UNIT_KM).replace(' km', '')} km/s`)
      if (st.target) { row(328, 'Trip', `${Math.round(sim.autopilot * 100)}%`); g.fillStyle = '#12222c'; g.fillRect(28, 350, 456, 14); g.fillStyle = AMBER; g.fillRect(28, 350, 456 * sim.autopilot, 14) }
      g.fillStyle = DIM; g.font = `400 25px ${FONT}`; g.fillText(real ? 'True scale' : 'Cinematic scale, compressed', 28, 488)
    } else if (i === 5) {
      title('Flight'); row(122, 'Pitch', `${Math.round(pitch)}°`); row(176, 'Roll', `${Math.round(roll)}°`); row(230, 'Heading', `${Math.round(head)}°`); row(284, 'Steering', st.target ? 'Autopilot' : 'Manual', st.target ? AMBER : INK)
      row(338, 'Clock rate', sim.rate === 1 ? 'Real time' : sim.rate === 0 ? 'Paused' : `${sim.rate.toLocaleString('en-US')}×`); g.fillStyle = DIM; g.font = `400 25px ${FONT}`; g.fillText('Angles use the planets\' plane', 28, 488)
    } else if (i === 6) { // compass
      g.save(); g.translate(256, 268); g.strokeStyle = '#dfe9ea'; g.fillStyle = '#dfe9ea'; g.lineWidth = 3; g.beginPath(); g.arc(0, 0, 176, 0, 7); g.stroke(); g.font = `600 26px ${FONT}`; g.textAlign = 'center'
      for (let a = 0; a < 360; a += 10) { g.save(); g.rotate((a - head) * D); g.beginPath(); g.moveTo(0, -176); g.lineTo(0, a % 30 ? -164 : -154); g.stroke(); if (a % 30 === 0) g.fillText(String(a / 10), 0, -126); g.restore() }
      g.fillStyle = '#ff5ad0'; g.beginPath(); g.moveTo(0, -112); g.lineTo(14, -78); g.lineTo(5, -78); g.lineTo(5, 90); g.lineTo(-5, 90); g.lineTo(-5, -78); g.lineTo(-14, -78); g.fill(); g.restore(); g.fillStyle = GREEN; g.font = `600 28px ${FONT}`; g.fillText(`Heading ${Math.round(head)}°`, 28, 42)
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
      {o.frames.map((g, i) => <mesh key={i} geometry={g} material={o.frame} castShadow receiveShadow />)}
      {/* cabin shell, so sunlight only enters through the windows */}
      <mesh material={o.wall} position={[0, 0.05, 0.5]} castShadow><cylinderGeometry args={[1.0, 1.0, 1.7, 40, 1, true, -Math.PI / 2 - 0.12, Math.PI + 0.24]} /></mesh>
      <mesh material={o.dark} position={[0, -0.64, 0]} castShadow><cylinderGeometry args={[1.24, 1.24, 0.74, 48, 1, true, Math.PI / 2 - 0.3, Math.PI + 0.6]} /></mesh>
      <mesh material={o.dark} position={[0, -0.98, 0.2]} rotation={[-Math.PI / 2, 0, 0]} castShadow><circleGeometry args={[1.7, 40]} /></mesh>
      <mesh material={o.wall} position={[0, 0.62, 0.35]} rotation={[Math.PI / 2, 0, 0]} castShadow><circleGeometry args={[1.45, 40]} /></mesh>
      <group position={[0, 0.5, -0.36]} rotation={[Math.PI / 2 - 0.42, 0, 0]}>
        <mesh material={o.over} receiveShadow castShadow><boxGeometry args={[1.5, 0.46, 0.03]} /></mesh>
        <group position={[0, 0, 0.016]}><Controls sw={[...row(-0.68, -0.4, -0.07, 6), ...row(-0.68, -0.4, -0.15, 6), ...row(-0.26, 0.02, -0.07, 6), ...row(-0.26, 0.02, -0.15, 6), ...row(0.16, 0.4, -0.08, 5), ...row(0.16, 0.44, 0.07, 6), ...row(-0.6, -0.46, 0.08, 3), ...row(-0.22, -0.1, 0.08, 3), ...row(0.58, 0.68, 0.08, 3)]} kn={[...row(-0.66, -0.4, 0.14, 4), ...row(-0.26, 0.02, 0.14, 4), ...row(0.16, 0.4, 0.15, 3), ...row(0.2, 0.4, -0.16, 3), [0.6, -0.1], [0.68, -0.1]]} rings={[[0.12, 0.12], [0.52, -0.05]]} /></group>
      </group>
      {/* the hood over the displays, with a soft black top */}
      <mesh material={o.dark} position={[0, -0.27, -0.62]} scale={[1, 0.04, 0.4]} castShadow receiveShadow><cylinderGeometry args={[0.98, 0.98, 1, 64, 1, false, Math.PI / 2, Math.PI]} /></mesh>
      <group position={[0, -0.272, -0.61]} rotation={[-0.35, 0, 0]}>
        <mesh material={o.hood} castShadow receiveShadow><boxGeometry args={[1.0, 0.075, 0.03]} /></mesh>
        <group position={[0, 0, 0.016]}><Controls sw={[...row(-0.45, -0.3, -0.008, 4), ...row(0.3, 0.45, -0.008, 4)]} kn={[[-0.26, 0], [0.26, 0]]} /></group>
      </group>
      {/* main panel */}
      <group position={[0, -0.585, -0.7]} rotation={[-0.4, 0, 0]}>
        <mesh material={o.main} position={[0, 0, -0.016]} receiveShadow castShadow><boxGeometry args={[1.76, 0.44, 0.03]} /></mesh>
        {SCREENS.map(([x, y, d], i) => (
          <group key={i} position={[...at(x, y), 0]}>
            <mesh material={o.bezel} castShadow receiveShadow><boxGeometry args={[0.188, 0.176, 0.026]} /></mesh>
            <mesh material={o.trim} position={[0, 0.008, 0.0125]}><boxGeometry args={[0.152, 0.14, 0.003]} /></mesh>
            <mesh position={[0, 0.008, 0.0145]}><planeGeometry args={[0.144, 0.132]} /><meshBasicMaterial map={o.mfd[d].t} color="#e6e6e6" /></mesh>
            {[-2.5, -1.5, -0.5, 0.5, 1.5, 2.5].map((k) => <mesh key={k} material={metal.black} position={[k * 0.0195, -0.076, 0.014]}><boxGeometry args={[0.009, 0.008, 0.005]} /></mesh>)}
            {[-1, 1].map((k) => <mesh key={k} material={metal.black} position={[k * 0.083, -0.062, 0.018]} rotation={[Math.PI / 2, 0, 0]}><cylinderGeometry args={[0.008, 0.0085, 0.013, 20]} /></mesh>)}
          </group>
        ))}
        <Controls sw={P([170, 660], [195, 660], [218, 660], [190, 702], [213, 702], [285, 655], [318, 655], [340, 655], [402, 698], [1140, 637], [1163, 637], [1187, 637], [1165, 680], [1188, 680], [1238, 633], [1270, 633], [1295, 633], [1275, 678])} kn={P([372, 652], [1108, 700])} pb={P([88, 697], [125, 697], [92, 663], [118, 663], [142, 663], [268, 702], [355, 688], [405, 658], [745, 676], [768, 667], [745, 704], [792, 672], [1074, 675], [1100, 675], [1056, 641], [1078, 641], [1248, 680], [700, 440], [720, 440], [740, 440], [760, 440], [700, 462], [720, 462], [740, 462], [760, 462])} rings={P([293, 702], [158, 710], [770, 706], [1137, 688], [1225, 655])} />
      </group>
      {[-1, 1].map((s) => (
        <group key={s} position={[s * 0.92, -0.5, -0.28]} rotation={[0, -s * 1.12, 0]}><group rotation={[-0.62, 0, 0]}>
          <mesh material={o.side} castShadow receiveShadow><boxGeometry args={[0.5, 0.62, 0.03]} /></mesh>
          <group position={[0, 0, 0.016]}><Controls sw={[...row(-0.17, 0.17, 0.24, 7), ...row(-0.17, 0.17, 0.17, 7), ...row(-0.05, 0.17, 0.04, 5), ...row(-0.17, 0.17, -0.18, 7), ...row(-0.17, 0.05, -0.25, 5)]} kn={[[-0.16, 0.02], [-0.11, -0.04], [0.02, -0.04], [0.12, -0.04]]} pb={row(0.1, 0.18, -0.25, 3)} rings={[[-0.16, -0.05]]} /></group>
        </group></group>
      ))}
      {/* centre console with the two computer keypads */}
      <group position={[0, -0.79, -0.42]} rotation={[-0.95, 0, 0]}>
        <mesh material={o.console} castShadow receiveShadow><boxGeometry args={[0.56, 0.34, 0.05]} /></mesh>
        {[-1, 1].map((s) => <mesh key={s} material={o.keypad} position={[s * 0.205, 0.005, 0.03]} castShadow><boxGeometry args={[0.12, 0.27, 0.014]} /></mesh>)}
        <group position={[0, 0, 0.026]}><Controls sw={[...row(-0.105, 0.105, 0.11, 6), [-0.1, 0.05], [0.1, 0.05], [-0.105, -0.12], [-0.07, -0.12], [0.105, -0.11]]} rings={[[-0.04, 0.04]]} pb={row(-0.03, 0.05, -0.07, 4)} /></group>
      </group>
      {/* brass pedal units in each footwell */}
      {[-1, 1].map((s) => (
        <group key={s} position={[s * 0.5, -0.86, -0.62]}>
          <mesh material={metal.brass} castShadow><cylinderGeometry args={[0.036, 0.042, 0.2, 28]} /></mesh>
          <mesh material={metal.brass} position={[0, 0.115, 0]} rotation={[0, 0, Math.PI / 2]} castShadow><cylinderGeometry args={[0.024, 0.024, 0.25, 24]} /></mesh>
          {[-1, 1].map((k) => <group key={k}><mesh material={metal.brass} position={[k * 0.115, 0.03, 0.01]} rotation={[0.12, 0, k * 0.1]} castShadow><boxGeometry args={[0.03, 0.2, 0.05]} /></mesh><mesh material={o.bezel} position={[k * 0.19, -0.02, 0.03]} rotation={[-0.5, 0, 0]} castShadow><boxGeometry args={[0.11, 0.12, 0.012]} /></mesh></group>)}
        </group>
      ))}
      {/* head-up display glass */}
      <group position={[0, -0.13, -0.66]} rotation={[-0.12, 0, 0]}>
        <mesh material={o.glass}><planeGeometry args={[0.25, 0.23]} /></mesh>
        <mesh position={[0, 0, 0.001]} renderOrder={8}><planeGeometry args={[0.23, 0.23]} /><meshBasicMaterial map={o.hud.t} transparent blending={THREE.AdditiveBlending} depthWrite={false} toneMapped={false} /></mesh>
        {[-1, 1].map((s) => <mesh key={s} material={o.trim} position={[s * 0.128, -0.02, 0]}><boxGeometry args={[0.007, 0.25, 0.012]} /></mesh>)}
      </group>
      <group ref={stick} position={[0.36, -0.66, -0.4]}>
        <mesh material={o.trim} position={[0, 0.03, 0]}><cylinderGeometry args={[0.012, 0.03, 0.07, 24]} /></mesh>
        <mesh material={o.rubber} position={[0, 0.12, 0]} castShadow><capsuleGeometry args={[0.02, 0.09, 8, 20]} /></mesh>
        <mesh position={[0, 0.18, 0.016]}><sphereGeometry args={[0.007, 16, 12]} /><meshStandardMaterial color="#b3261e" roughness={0.4} /></mesh>
      </group>
      <group ref={lever} position={[-0.36, -0.68, -0.4]}>
        <mesh material={o.trim} position={[0, 0.05, 0]}><boxGeometry args={[0.014, 0.11, 0.014]} /></mesh>
        <mesh material={o.rubber} position={[0, 0.115, 0]} rotation={[0, 0, Math.PI / 2]} castShadow><capsuleGeometry args={[0.016, 0.05, 8, 16]} /></mesh>
      </group>
      <pointLight position={[0, 0.25, 0.25]} intensity={0.085} distance={1} decay={2} color="#f4f3ee" />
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
