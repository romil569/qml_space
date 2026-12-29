import { useFrame } from '@react-three/fiber'
import * as THREE from 'three'
import { ALL, SUN_RADIUS } from '../bodies'
import { DEEP } from '../deep'
import { deepPos, eyeOf } from '../deepmath'
import { compute, radius } from '../ephemeris'
import { sim } from '../sim'
import { useStore } from '../store'

const v = new THREE.Vector3(), UP = new THREE.Vector3(0, 1, 0)
const real = () => useStore.getState().scale === 'true'
const sky = { pos: sim.bodies, ...sim.sky }
const update = () => { for (const [id, p] of sim.prev) p.copy(sim.bodies.get(id)!); compute(sim.ms, real(), sky); for (const d of DEEP) deepPos(d, real(), sim.bodies.get(d.id)!) }

/** Start above Earth's sunlit side. */
export function startPose() {
  update(); update()
  const e = sim.bodies.get('earth')!, k = real() ? 0.86 : 1
  const sun = e.clone().negate().normalize(), side = new THREE.Vector3().crossVectors(sun, UP).normalize()
  sim.pos.copy(e).addScaledVector(sun, 23 * k).addScaledVector(side, 30 * k).add(new THREE.Vector3(0, 9 * k, 0))
  if (real()) sim.pos.sub(e).setLength(20 * 1.075).add(e) // about 480 km up
  const look = real() ? e.clone().addScaledVector(side, -24).addScaledVector(sun, 14) : e.clone().addScaledVector(side, -14).addScaledVector(sun, 14)
  const up = real() ? sim.pos.clone().sub(e).normalize() : UP
  sim.quat.setFromRotationMatrix(new THREE.Matrix4().lookAt(sim.pos, look, up))
  if (!real()) sim.quat.multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), -0.45))
}
// Switching scale keeps the shuttle beside the same body, at the same number of radii away.
let was = useStore.getState().scale
useStore.subscribe((s) => {
  if (s.scale === was) return
  const id = sim.nearest === 'belt' ? 'mars' : sim.nearest, off = sim.pos.clone().sub(sim.bodies.get(id)!).divideScalar(radius(id, was === 'true'))
  was = s.scale; update(); update()
  sim.pos.copy(sim.bodies.get(id)!).addScaledVector(off.setLength(Math.min(off.length(), 8)), radius(id, s.scale === 'true')); sim.speed = sim.throttle = 0
})
startPose()

/** Moves every body to its real place for the current date, and carries the shuttle along with whatever it is near. */
export function Clock() {
  useFrame((_, raw) => {
    const dt = Math.min(raw, 0.1), t = real()
    sim.ms += dt * 1000 * sim.rate
    update()
    // Stay beside the body you are near, even when the date jumps.
    if (sim.docked && !sim.autopilot) sim.pos.add(v.copy(sim.bodies.get(sim.nearest)!).sub(sim.prev.get(sim.nearest)!))
    let best = 'sun', d = Infinity, dist = 0
    for (const id of ['sun', ...ALL.map((b) => b.id), ...(t ? [] : ['belt'])]) {
      const R = radius(id, t), k = sim.pos.distanceTo(sim.bodies.get(id)!) - R, w = k / (id === 'belt' ? 60 : id === 'sun' && !t ? SUN_RADIUS * 0.6 : R); if (w < d) { d = w; best = id; dist = k }
    }
    // Deep-space places only take over once you are clearly on your way to one.
    for (const p of DEEP) { const R = radius(p.id, t), k = sim.pos.distanceTo(sim.bodies.get(p.id)!), w = (k / R / eyeOf(p)) * 10; if (w < d) { d = w; best = p.id; dist = Math.max(R * 0.4, k - R) } }
    sim.docked = best !== 'belt' && d < 12
    sim.nearestDist = dist
    if (best !== sim.nearest) { sim.nearest = best; useStore.getState().set({ nearest: best }) }
  }, -10)
  return null
}
