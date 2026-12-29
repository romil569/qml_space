import { useFrame } from '@react-three/fiber'
import * as THREE from 'three'
import { ALL, PLANETS, byId, type Body } from '../bodies'
import { sim } from '../sim'
import { useStore } from '../store'

const v = new THREE.Vector3()
function place(b: Body, out: THREE.Vector3) {
  const a = b.angle + (sim.time / b.period) * Math.PI * 2
  out.set(Math.cos(a) * b.orbit, Math.sin(a) * b.orbit * (b.incl ?? 0), -Math.sin(a) * b.orbit)
  if (b.parent) {
    const p = byId.get(b.parent)!
    if (p.tilt > 20 && p.id !== 'earth') out.applyAxisAngle(v.set(0, 0, 1), -THREE.MathUtils.degToRad(p.tilt))
    out.add(sim.bodies.get(b.parent)!)
  }
}
for (const b of ALL) { const p = new THREE.Vector3(); sim.bodies.set(b.id, p); place(b, p); sim.prev.set(b.id, p.clone()) }

/** Start in low Earth orbit on the sunlit side, with the Moon ahead. */
export function startPose() {
  const e = sim.bodies.get('earth')!
  const sun = e.clone().negate().normalize(), side = new THREE.Vector3().crossVectors(sun, new THREE.Vector3(0, 1, 0)).normalize()
  sim.pos.copy(e).addScaledVector(sun, 23).addScaledVector(side, 30).add(new THREE.Vector3(0, 9, 0))
  const look = e.clone().addScaledVector(side, -14).addScaledVector(sun, 14)
  sim.quat.setFromRotationMatrix(new THREE.Matrix4().lookAt(sim.pos, look, new THREE.Vector3(0, 1, 0)))
  sim.quat.multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), -0.45)) // bank the wings toward the Sun
}
startPose()

/** Moves every body, and carries the shuttle along with whichever planet it is near. */
export function Clock() {
  useFrame((_, dt) => {
    sim.time += Math.min(dt, 0.1)
    for (const b of ALL) { sim.prev.get(b.id)!.copy(sim.bodies.get(b.id)!); place(b, sim.bodies.get(b.id)!) }
    let best = PLANETS[0], d = Infinity
    for (const b of PLANETS) { const k = sim.pos.distanceTo(sim.bodies.get(b.id)!) - b.radius; if (k < d) { d = k; best = b } }
    if (d < best.radius * 9 && sim.autopilot === 0) sim.pos.add(v.copy(sim.bodies.get(best.id)!).sub(sim.prev.get(best.id)!))
    sim.nearestDist = d
    if (best.id !== sim.nearest) { sim.nearest = best.id; useStore.getState().set({ nearest: best.id }) }
  }, -10)
  return null
}
