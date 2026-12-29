import * as THREE from 'three'
import { Body as B, RotateVector, Rotation_EQD_EQJ, SiderealTime, Vector as Vec, GeoMoon, HelioVector, JupiterMoons, MakeTime, RotationAxis, type Vector } from 'astronomy-engine'
import { deepById } from './deep'
import { deepHeight } from './deepmath'
import { ALL, AU_KM, PLANETS, SUN_KM, SUN_RADIUS, UNIT_KM, byId, type Body } from './bodies'

/** Real positions and rotation for a date, from the astronomy-engine library. */
const EPS = THREE.MathUtils.degToRad(23.4392911), CE = Math.cos(EPS), SE = Math.sin(EPS)
/** J2000 equatorial axes to scene axes: the ecliptic is the scene's floor and +Y is ecliptic north. */
const scene = (v: { x: number; y: number; z: number }, o: THREE.Vector3) => o.set(v.x, -v.y * SE + v.z * CE, -(v.y * CE + v.z * SE))
const AST: Record<string, B> = { mercury: B.Mercury, venus: B.Venus, earth: B.Earth, moon: B.Moon, mars: B.Mars, jupiter: B.Jupiter, saturn: B.Saturn, uranus: B.Uranus, neptune: B.Neptune, sun: B.Sun }
/** Moons whose place along the orbit is not computed from a real ephemeris. */
export const illustrative = (id: string) => !!byId.get(id)?.parent && !['moon', 'io', 'europa', 'ganymede', 'callisto'].includes(id)

export type Sky = { pos: Map<string, THREE.Vector3>; rot: Map<string, THREE.Quaternion>; au: Map<string, number> }
export const radius = (id: string, real: boolean) => { const b = byId.get(id), d = deepById.get(id); return d ? deepHeight(d, real) / 2 : id === 'belt' ? 7 : b ? (real ? b.km / UNIT_KM : b.radius) : real ? SUN_KM / UNIT_KM : SUN_RADIUS }

const n = new THREE.Vector3(), node = new THREE.Vector3(), m = new THREE.Vector3(), p = new THREE.Vector3(), z = new THREE.Vector3(), v = new THREE.Vector3(), M = new THREE.Matrix4()
const poles = new Map<string, [THREE.Vector3, THREE.Vector3]>()
function spin(id: string, date: ReturnType<typeof MakeTime>, q: THREE.Quaternion) {
  if (id === 'earth') { // the library's own axis model is about 0.8 degrees off for Earth, so use Greenwich sidereal time
    const r = Rotation_EQD_EQJ(date), g = THREE.MathUtils.degToRad(SiderealTime(date) * 15)
    scene(RotateVector(r, new Vec(0, 0, 1, date)), n).normalize(); scene(RotateVector(r, new Vec(Math.cos(g), Math.sin(g), 0, date)), p).normalize()
    poles.set(id, [p.clone(), m.crossVectors(n, p).clone()]); q.setFromRotationMatrix(M.makeBasis(p, n, z.crossVectors(p, n))); return
  }
  const a = RotationAxis(AST[id], date), ra = THREE.MathUtils.degToRad(a.ra * 15), w = THREE.MathUtils.degToRad(a.spin % 360)
  scene(a.north, n).normalize(); scene({ x: -Math.sin(ra), y: Math.cos(ra), z: 0 }, node).normalize(); m.crossVectors(n, node)
  poles.set(id, [node.clone(), m.clone()])
  p.copy(node).multiplyScalar(Math.cos(w)).addScaledVector(m, Math.sin(w)) // direction of the prime meridian
  q.setFromRotationMatrix(M.makeBasis(p, n, z.crossVectors(p, n)))
}
function place(b: Body, rel: THREE.Vector3, dist: number, real: boolean, out: THREE.Vector3) { // rel is a direction, dist is in the body's own unit
  return out.copy(rel).normalize().multiplyScalar(real ? (dist * (b.parent ? 1 : AU_KM)) / UNIT_KM : (b.orbit * dist) / b.au)
}
export function compute(ms: number, real: boolean, s: Sky) {
  const t = MakeTime(new Date(ms)), jm = JupiterMoons(t) as unknown as Record<string, Vector>
  for (const b of PLANETS) {
    scene(HelioVector(AST[b.id], t), v); const r = v.length(); s.au.set(b.id, r); place(b, v, r, real, s.pos.get(b.id)!); spin(b.id, t, s.rot.get(b.id)!)
  }
  spin('sun', t, s.rot.get('sun')!)
  for (const b of ALL) {
    if (!b.parent) continue
    const o = s.pos.get(b.id)!, q = s.rot.get(b.id)!
    if (b.id === 'moon' || jm[b.id]) { scene(b.id === 'moon' ? GeoMoon(t) : jm[b.id], v); place(b, v, v.length() * AU_KM, real, o); s.au.set(b.id, v.length() * AU_KM) }
    else {
      const [a, c] = poles.get(b.parent)!, th = b.angle + ((t.ut / b.days) % 1) * Math.PI * 2, i = THREE.MathUtils.degToRad(b.incl ?? 0), north = z.crossVectors(a, c)
      v.copy(a).multiplyScalar(Math.cos(th)).addScaledVector(c, Math.sin(th) * Math.cos(i)).addScaledVector(north, Math.sin(th) * Math.sin(i)); place(b, v, b.au, real, o)
    }
    if (b.id === 'moon') spin('moon', t, q)
    else { // these moons keep one face toward their planet
      const [a, c] = poles.get(b.parent)!; n.crossVectors(a, c); p.copy(o).negate().addScaledVector(n, o.dot(n)).normalize(); q.setFromRotationMatrix(M.makeBasis(p, n, z.crossVectors(p, n)))
    }
    o.add(s.pos.get(b.parent)!)
  }
}
/** One full orbit, starting at the given date. */
export function orbitPath(b: Body, ms: number, real: boolean, steps: number) {
  return Array.from({ length: steps + 1 }, (_, i) => { scene(HelioVector(AST[b.id], new Date(ms + ((i % steps) / steps) * b.days * 864e5)), v); return place(b, v, v.length(), real, new THREE.Vector3()) })
}
