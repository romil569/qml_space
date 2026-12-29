import * as THREE from 'three'
import { ALL } from './bodies'
import { DEEP } from './deep'
import type { Sky } from './ephemeris'

const ids = ['sun', ...ALL.map((b) => b.id)]
const vecs = () => new Map([...ids, ...DEEP.map((d) => d.id)].map((id) => [id, new THREE.Vector3()]))
/** Fast-changing state, kept outside React so nothing re-renders every frame. Positions are in world units with the Sun at the origin. */
export const sim = {
  pos: new THREE.Vector3(), quat: new THREE.Quaternion(), speed: 0, throttle: 0, boost: false, warp: 0,
  jet: { yaw: 0, pitch: 0, roll: 0, brake: 0 }, // what the small thrusters are doing
  ms: Date.now(), rate: 60, autopilot: 0, hide: false, fov: 48, // hide: leaves the shuttle out, for comparison pictures
  nearest: 'earth', nearestDist: 0, docked: true,
  bodies: vecs(), prev: vecs(), sky: { rot: new Map(ids.map((id) => [id, new THREE.Quaternion()])), au: new Map<string, number>() } as Omit<Sky, 'pos'>,
  input: { yaw: 0, pitch: 0, roll: 0, orbiting: false, brake: false, keys: new Set<string>(), stickX: 0, stickY: 0 },
}

/**
 * Everything is drawn relative to the shuttle, which keeps numbers small and steady even at Neptune's true distance.
 * Far things are pulled closer and shrunk by the same factor about the camera, so they look identical but fit the depth range.
 */
export const frame = { origin: new THREE.Vector3(), K: 1, near: 12000, cam: new THREE.Vector3() }
export function project(world: THREE.Vector3, out: THREE.Vector3) {
  out.copy(world).sub(frame.origin).multiplyScalar(frame.K).sub(frame.cam)
  const d = out.length(), f = d > frame.near ? (frame.near * (1 + Math.log(d / frame.near))) / d : 1
  out.multiplyScalar(f).add(frame.cam)
  return frame.K * f
}
