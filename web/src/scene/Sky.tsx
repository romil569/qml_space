import { useEffect, useMemo, useRef, useState } from 'react'
import { useFrame } from '@react-three/fiber'
import * as THREE from 'three'
import { ALL } from '../bodies'
import { at } from '../deepmath'
import { radius } from '../ephemeris'
import { project, sim } from '../sim'
import { useStore } from '../store'
import { useTexture } from './textures'

/** NASA's sky maps are in equatorial coordinates with right ascension growing to the left. This turns them into the scene's axes. */
const CELESTIAL = new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(at(0, 0), at(0, 90), at(90, 0).negate()))

/** Camera exposure for the sky: 1 in the dark, near 0 when a bright sunlit body fills the view, as in real photographs. */
export const expo = { v: 1, near: 0 } // near: how close a bright deep-space place is, which dims the Milky Way behind it
const o = new THREE.Vector3(), f = new THREE.Vector3(), sun = new THREE.Vector3()
function meter(camera: THREE.Camera, real: boolean) {
  let lit = 0; camera.getWorldDirection(f); project(sim.bodies.get('sun')!, sun)
  for (const id of LIT) {
    const k = project(sim.bodies.get(id)!, o), R = k * radius(id, real); const s = v.copy(sun).sub(o).normalize(); o.sub(camera.position); const d = o.length(), a = Math.asin(Math.min(1, R / d)); o.divideScalar(d)
    const off = Math.acos(THREE.MathUtils.clamp(o.dot(f), -1, 1)), seen = 1 - THREE.MathUtils.smoothstep(off - a, 0.35, 0.75), phase = id === 'sun' ? 40 : 0.5 - 0.5 * o.dot(s)
    lit += a * a * phase * seen
  }
  return 1 / (1 + lit * 260)
}
const LIT = ['sun', ...ALL.map((b) => b.id)], v = new THREE.Vector3()

export function Sky() {
  const quality = useStore((s) => s.quality), map = useTexture('milkyway')
  const group = useRef<THREE.Group>(null!), band = useRef<THREE.MeshBasicMaterial>(null!), [stars, setStars] = useState<THREE.BufferGeometry | null>(null)
  // The 9,000 brightest stars, measured from NASA's Hipparcos and Tycho star map: direction, colour and brightness.
  useEffect(() => {
    let live = true
    fetch('/stars.bin').then((r) => r.arrayBuffer()).then((b) => {
      const n = Math.min(quality === 'low' ? 3000 : 9000, b.byteLength / 10), D = new DataView(b), pos = new Float32Array(n * 3), col = new Float32Array(n * 3), size = new Float32Array(n)
      for (let i = 0; i < n; i++) {
        const x = D.getInt16(i * 10, true) / 32767, y = D.getInt16(i * 10 + 2, true) / 32767, z = D.getInt16(i * 10 + 4, true) / 32767, flux = Math.pow(2, -D.getUint8(i * 10 + 9) / 20)
        at((Math.atan2(y, x) * 180) / Math.PI, (Math.asin(z) * 180) / Math.PI).multiplyScalar(960).toArray(pos, i * 3)
        const k = 0.16 + Math.pow(flux, 0.62) * 9; for (let c = 0; c < 3; c++) col[i * 3 + c] = Math.pow(D.getUint8(i * 10 + 6 + c) / 255, 0.8) * k
        size[i] = 1.0 + Math.pow(flux, 0.4) * 2.3
      }
      const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(pos, 3)); g.setAttribute('color', new THREE.BufferAttribute(col, 3)); g.setAttribute('size', new THREE.BufferAttribute(size, 1))
      if (live) setStars(g)
    }).catch(() => {})
    return () => { live = false }
  }, [quality])
  const starMat = useMemo(() => new THREE.ShaderMaterial({
    depthTest: false, depthWrite: false, blending: THREE.AdditiveBlending, uniforms: { dpr: { value: 1 }, e: { value: 1 } },
    vertexShader: `attribute float size; attribute vec3 color; varying vec3 c; uniform float dpr,e; void main(){ c=color*e; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.); gl_PointSize=size*dpr*1.6; }`,
    fragmentShader: `varying vec3 c; void main(){ float d=length(gl_PointCoord-.5)*2.; gl_FragColor=vec4(c*exp(-d*d*4.5)*step(d,1.),1.);
      #include <tonemapping_fragment>
      #include <colorspace_fragment>
    }`,
  }), [])
  useFrame(({ camera, gl }, dt) => {
    expo.v += (meter(camera, useStore.getState().scale === 'true') - expo.v) * Math.min(1, dt * 1.6)
    group.current.position.copy(camera.position); starMat.uniforms.dpr.value = gl.getPixelRatio(); starMat.uniforms.e.value = expo.v; band.current.color.setScalar(0.62 * expo.v * expo.v * (1 - 0.5 * expo.near)); expo.near = 0
  })
  return (
    <group ref={group}>
      <mesh renderOrder={-10} quaternion={CELESTIAL} scale={[1, 1, -1]}>
        <sphereGeometry args={[980, 64, 48]} />
        <meshBasicMaterial ref={band} map={map} side={THREE.BackSide} depthTest={false} depthWrite={false} />
      </mesh>
      {stars && <points geometry={stars} material={starMat} renderOrder={-8} frustumCulled={false} />}
    </group>
  )
}
