import { useEffect, useMemo, useRef } from 'react'
import { useFrame, useThree } from '@react-three/fiber'
import { Html, Line } from '@react-three/drei'
import * as THREE from 'three'
import { kind, useApi, type EventDetail } from '../api'
import { orbit } from './Flight'
import { rock } from './Belt'
import { frame, sim } from '../sim'
import { useStore } from '../store'

const MU = 398600.4418, KM = 20 / 6378.137, TURNS = 1.15 * Math.PI * 2
type Path = (back: number, out: THREE.Vector3) => THREE.Vector3

/** An ellipse with the event's real size and shape, turned so that it passes through the meeting point. */
function path(a: number, e: number, meet: number, up: boolean, r: THREE.Vector3, dir: THREE.Vector3): Path {
  const p = a * (1 - e * e), c = e > 1e-4 ? THREE.MathUtils.clamp((p / meet - 1) / e, -1, 1) : 1, nu = Math.acos(c) * (up ? 1 : -1)
  return (back, out) => { const t = -back; return out.copy(r).multiplyScalar(Math.cos(t)).addScaledVector(dir, Math.sin(t)).multiplyScalar((p / (1 + e * Math.cos(nu + t))) * KM) }
}
export function geometry(ev: EventDetail) {
  const g = ev.geometry, r = new THREE.Vector3(0, 0, 1), t = new THREE.Vector3(1, 0, 0), n = new THREE.Vector3(0, 1, 0)
  const vt = Math.sqrt(MU / g.t_j2k_sma) // km/s
  const v = t.clone().multiplyScalar(vt + g.relative_velocity_t / 1000).addScaledVector(n, g.relative_velocity_n / 1000)
  return {
    target: path(g.t_j2k_sma, g.t_j2k_ecc, g.t_j2k_sma, true, r, t), chaser: path(g.c_j2k_sma, g.c_j2k_ecc, g.t_j2k_sma, g.relative_velocity_r > 0, r, v.clone().normalize()),
    angle: THREE.MathUtils.radToDeg(t.angleTo(v)),
  }
}

const foil = new THREE.MeshStandardMaterial({ color: '#c8923e', metalness: 0.85, roughness: 0.38, envMapIntensity: 1.6 })
const alloy = new THREE.MeshStandardMaterial({ color: '#b9bfc6', metalness: 0.7, roughness: 0.4 })
function cells() {
  const c = document.createElement('canvas'); c.width = 256; c.height = 128; const x = c.getContext('2d')!
  x.fillStyle = '#0c1a3f'; x.fillRect(0, 0, 256, 128)
  for (let i = 0; i < 16; i++) for (let j = 0; j < 8; j++) { x.fillStyle = `hsl(${222 + ((i * 7 + j * 3) % 8)} 62% ${17 + ((i * 5 + j * 11) % 6)}%)`; x.fillRect(i * 16 + 1, j * 16 + 1, 14, 14); x.fillStyle = 'rgba(190,205,230,.35)'; x.fillRect(i * 16 + 7.5, j * 16 + 1, 1, 14) }
  const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; t.anisotropy = 8; return t
}
function Satellite() {
  const solar = useMemo(() => new THREE.MeshStandardMaterial({ map: cells(), metalness: 0.35, roughness: 0.25, side: THREE.DoubleSide }), [])
  const dish = useMemo(() => new THREE.LatheGeometry(Array.from({ length: 14 }, (_, i) => new THREE.Vector2((i / 13) * 0.16, (i / 13) ** 2 * 0.06)), 40), [])
  return (
    <group>
      <mesh material={foil}><boxGeometry args={[0.26, 0.3, 0.42]} /></mesh>
      <mesh material={alloy} position={[0, 0, 0.225]}><boxGeometry args={[0.22, 0.26, 0.03]} /></mesh>
      {[-1, 1].map((s) => (
        <group key={s} position={[s * 0.18, 0, 0]}>
          <mesh material={alloy} rotation={[0, 0, Math.PI / 2]}><cylinderGeometry args={[0.012, 0.012, 0.14, 12]} /></mesh>
          {[0, 1, 2].map((i) => <mesh key={i} material={solar} position={[s * (0.22 + i * 0.31), 0, 0]}><boxGeometry args={[0.295, 0.34, 0.01]} /></mesh>)}
        </group>
      ))}
      <mesh geometry={dish} material={alloy} position={[0, -0.2, 0.05]} rotation={[Math.PI, 0, 0]} />
      <mesh material={alloy} position={[0, 0.22, -0.1]}><cylinderGeometry args={[0.03, 0.05, 0.14, 20]} /></mesh>
      <mesh material={alloy} position={[0.08, 0.24, 0.12]}><cylinderGeometry args={[0.004, 0.004, 0.22, 8]} /></mesh>
    </group>
  )
}
function Debris({ type }: { type: string }) {
  const g = useMemo(() => rock(12, 8), [])
  if (type === 'PAYLOAD') return <Satellite />
  if (type === 'ROCKET BODY') return (
    <group rotation={[0, 0, Math.PI / 2]}>
      <mesh material={alloy}><cylinderGeometry args={[0.13, 0.13, 0.7, 48]} /></mesh>
      <mesh material={foil} position={[0, 0.36, 0]}><cylinderGeometry args={[0.1, 0.13, 0.04, 48]} /></mesh>
      <mesh material={alloy} position={[0, -0.44, 0]}><cylinderGeometry args={[0.03, 0.1, 0.2, 40, 1, true]} /></mesh>
    </group>
  )
  return <mesh geometry={g} material={alloy} scale={[0.24, 0.13, 0.17]} />
}

const E1 = new THREE.Vector3(), tmp = new THREE.Vector3(), A = new THREE.Vector3(), B = new THREE.Vector3(), M = new THREE.Matrix4()
export function Encounter({ id }: { id: number }) {
  const { data } = useApi<EventDetail>(`/api/events/${id}`)
  return data && data.id === id ? <Scene key={id} ev={data} /> : null
}
function Scene({ ev }: { ev: EventDetail }) {
  const root = useRef<THREE.Group>(null!), sat = useRef<THREE.Group>(null!), deb = useRef<THREE.Group>(null!)
  const { camera, size } = useThree()
  const view = useRef({ az: 0.55, el: 0.3, r: 0 })
  const g = useMemo(() => geometry(ev), [ev])
  const [ring1, ring2] = useMemo(() => [g.target, g.chaser].map((p) => Array.from({ length: 241 }, (_, i) => p((i / 240) * Math.PI * 2, new THREE.Vector3()))), [g])
  const basis = useMemo(() => {
    const sun = sim.bodies.get('earth')!.clone().negate().normalize(), side = new THREE.Vector3().crossVectors(new THREE.Vector3(0, 1, 0), sun).normalize()
    const z = sun.clone().multiplyScalar(0.8).addScaledVector(side, -0.45).add(new THREE.Vector3(0, 0.3, 0)).normalize()
    const x = new THREE.Vector3().crossVectors(new THREE.Vector3(0, 1, 0), z).normalize(), y = new THREE.Vector3().crossVectors(z, x)
    return new THREE.Quaternion().setFromRotationMatrix(M.makeBasis(x, y, z)).multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), 0.5))
  }, [])
  const gap = useMemo(() => new THREE.Vector3(ev.geometry.relative_position_t, ev.geometry.relative_position_n, ev.geometry.relative_position_r).normalize().multiplyScalar(0.75), [ev])
  useFrame((_, dt) => {
    const s = useStore.getState(), I = sim.input, V = view.current
    if (s.playing) { const p = Math.min(1, s.progress + dt / 16); s.set({ progress: p, playing: p < 1 }) }
    const p = useStore.getState().progress, back = (1 - p) * TURNS
    frame.origin.copy(sim.bodies.get('earth')!); frame.K = 1; frame.near = 12000; root.current.quaternion.copy(basis)
    g.target(back, sat.current.position); g.chaser(back, deb.current.position).add(gap)
    sat.current.lookAt(tmp.copy(g.target(back - 0.05, A)).applyQuaternion(basis).add(root.current.position)); deb.current.rotation.set(p * 9, p * 14, 0)
    // The camera orbits the meeting point and closes in as the approach nears.
    V.az -= I.yaw * dt * 1.4; V.el = THREE.MathUtils.clamp(V.el + I.pitch * dt * 1.1, -0.25, 1.35)
    const close = THREE.MathUtils.smoothstep(p, 0.8, 0.99), want = THREE.MathUtils.lerp(44, 6.2, close) * orbit.zoom
    V.r = V.r ? V.r + (want - V.r) * Math.min(1, dt * 4) : want
    g.target(0, E1)
    // Never let the view pass through Earth: tilt around the outward direction.
    B.set(Math.sin(V.az) * Math.cos(V.el), Math.sin(V.el), Math.cos(V.az) * Math.cos(V.el) + 0.35).normalize()
    tmp.copy(E1).multiplyScalar(THREE.MathUtils.lerp(0.45, 1, close)).addScaledVector(B, V.r)
    if (tmp.length() < 24) tmp.setLength(24)
    camera.position.copy(tmp).applyQuaternion(basis).add(root.current.position)
    camera.up.set(0, 1, 0)
    camera.lookAt(A.copy(E1).multiplyScalar(THREE.MathUtils.lerp(0.45, 1, close)).applyQuaternion(basis).add(root.current.position))
    const cam = camera as THREE.PerspectiveCamera, wide = size.width > 820
    cam.fov = 42; frame.cam.copy(camera.position)
    cam.setViewOffset(size.width, size.height, wide ? 225 : 0, wide ? 0 : size.height * 0.3, size.width, size.height)
    const k = THREE.MathUtils.lerp(2.6, 1, close); sat.current.scale.setScalar(k); deb.current.scale.setScalar(k)
  }, -4)
  // Give the camera back to the shuttle when the encounter closes.
  useEffect(() => () => (camera as THREE.PerspectiveCamera).clearViewOffset(), [camera])
  return (
    <group ref={root}>
      <Line points={ring1} color="#7cc4ff" lineWidth={1.6} transparent opacity={0.75} />
      <Line points={ring2} color="#ffb454" lineWidth={1.6} transparent opacity={0.75} />
      <group ref={sat}><Satellite /><Html center position={[0, 0.75, 0]} className="tag tag-a" zIndexRange={[5, 0]}>Satellite</Html></group>
      <group ref={deb}><Debris type={ev.object_type} /><Html center position={[0, -0.6, 0]} className="tag tag-b" zIndexRange={[5, 0]}>{kind(ev.object_type)}</Html></group>
    </group>
  )
}
