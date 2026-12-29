import * as THREE from 'three'
import { DEEP, type Deep } from './deep'

const E = THREE.MathUtils.degToRad(23.4392911)
/** Right ascension and declination in degrees to a direction in the scene. */
export const at = (ra: number, dec: number) => {
  const a = THREE.MathUtils.degToRad(ra), d = THREE.MathUtils.degToRad(dec), x = Math.cos(d) * Math.cos(a), y = Math.cos(d) * Math.sin(a), z = Math.sin(d)
  return new THREE.Vector3(x, -y * Math.sin(E) + z * Math.cos(E), -(y * Math.cos(E) + z * Math.sin(E)))
}
/** In True scale the solar system is real, and these artistic places move out beyond it by one shared factor. */
export const STRETCH = 3000
const dirs = new Map(DEEP.map((d) => [d.id, at(d.ra, d.dec)]))
export const deepPos = (d: Deep, real: boolean, out: THREE.Vector3) => out.copy(dirs.get(d.id)!).multiplyScalar(d.dist * (real ? STRETCH : 1))
export const deepHeight = (d: Deep, real: boolean) => d.h * (real ? STRETCH : 1)
/** Where the photo lines up exactly, in picture heights in front of its middle. */
export const eyeOf = (d: Deep) => Math.max(1, d.aspect / 1.72) * 1.06 + d.depth * 0.1
/** The picture faces the solar system, with its top toward ecliptic north. */
export const deepTurn = (d: Deep) => {
  const z = dirs.get(d.id)!.clone().negate(), x = new THREE.Vector3(0, 1, 0).cross(z).normalize()
  return new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(x, z.clone().cross(x), z))
}
