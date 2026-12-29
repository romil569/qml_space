import { useMemo, useRef } from 'react'
import { useFrame } from '@react-three/fiber'
import * as THREE from 'three'
import { useStore } from '../store'
import { useTexture } from './textures'

/** Real Hubble photographs, blended into the sky. [texture, direction, size, brightness, roll] */
const PHOTOS: [string, [number, number, number], number, number, number][] = [
  ['orion', [-0.62, 0.42, -0.72], 0.3, 0.55, 0.3], ['westerlund', [0.75, 0.3, 0.55], 0.24, 0.42, -0.4],
  ['whirlpool', [0.35, 0.62, -0.7], 0.085, 0.85, 0.7], ['m82', [-0.8, -0.38, 0.35], 0.07, 0.85, -0.9],
]

function Photo({ p }: { p: (typeof PHOTOS)[number] }) {
  const map = useTexture(p[0])
  const ref = useRef<THREE.Mesh>(null!)
  const dir = useMemo(() => new THREE.Vector3(...p[1]).normalize().multiplyScalar(950), [p])
  const q = useMemo(() => new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().lookAt(new THREE.Vector3(), dir, new THREE.Vector3(0, 1, 0)))
    .multiply(new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), p[4])), [dir, p])
  return (
    <mesh ref={ref} position={dir} quaternion={q} scale={950 * p[2] * 2} renderOrder={-9}>
      <planeGeometry args={[1, 0.75]} />
      <meshBasicMaterial map={map} color={[p[3], p[3], p[3]]} blending={THREE.AdditiveBlending} depthTest={false} depthWrite={false} />
    </mesh>
  )
}

/** Turns the Milky Way map so that the galactic centre and pole sit where they really are in the sky. */
const GALAXY = (() => {
  const E = THREE.MathUtils.degToRad(23.4392911), at = (ra: number, dec: number) => {
    const a = THREE.MathUtils.degToRad(ra), d = THREE.MathUtils.degToRad(dec), x = Math.cos(d) * Math.cos(a), y = Math.cos(d) * Math.sin(a), z = Math.sin(d)
    return new THREE.Vector3(x, -y * Math.sin(E) + z * Math.cos(E), -(y * Math.cos(E) + z * Math.sin(E)))
  }
  const c = at(266.405, -28.936), n = at(192.859, 27.128); n.addScaledVector(c, -n.dot(c)).normalize()
  return new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().makeBasis(c, n.clone().negate(), new THREE.Vector3().crossVectors(n, c)))
})()
export function Sky() {
  const high = useStore((s) => s.quality) !== 'low'
  const map = useTexture('milkyway')
  const group = useRef<THREE.Group>(null!)
  const stars = useMemo(() => {
    const n = high ? 7000 : 2500, pos = new Float32Array(n * 3), col = new Float32Array(n * 3), size = new Float32Array(n)
    let s = 7
    const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647)
    const tints = [[0.62, 0.74, 1], [0.8, 0.88, 1], [1, 1, 1], [1, 0.93, 0.8], [1, 0.76, 0.55]]
    for (let i = 0; i < n; i++) {
      const z = rnd() * 2 - 1, a = rnd() * 6.2832, r = Math.sqrt(1 - z * z)
      pos.set([r * Math.cos(a) * 960, z * 960, r * Math.sin(a) * 960], i * 3)
      const m = Math.pow(rnd(), 9), t = tints[Math.floor(rnd() * 5)], b = 0.2 + rnd() * 0.45 + m * 3.2
      col.set([t[0] * b, t[1] * b, t[2] * b], i * 3)
      size[i] = 1.1 + rnd() * 0.6 + m * 2.6
    }
    const g = new THREE.BufferGeometry()
    g.setAttribute('position', new THREE.BufferAttribute(pos, 3)); g.setAttribute('color', new THREE.BufferAttribute(col, 3)); g.setAttribute('size', new THREE.BufferAttribute(size, 1))
    return g
  }, [high])
  const starMat = useMemo(() => new THREE.ShaderMaterial({
    depthTest: false, depthWrite: false, blending: THREE.AdditiveBlending, uniforms: { dpr: { value: 1 } },
    vertexShader: `attribute float size; attribute vec3 color; varying vec3 c; uniform float dpr; void main(){ c=color; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.); gl_PointSize=size*dpr*1.7; }`,
    fragmentShader: `varying vec3 c; void main(){ float d=length(gl_PointCoord-.5)*2.; gl_FragColor=vec4(c*exp(-d*d*4.5)*step(d,1.),1.);
      #include <tonemapping_fragment>
      #include <colorspace_fragment>
    }`,
  }), [])
  useFrame(({ camera, gl }) => { group.current.position.copy(camera.position); starMat.uniforms.dpr.value = gl.getPixelRatio() })
  return (
    <group ref={group}>
      <mesh renderOrder={-10} quaternion={GALAXY}>
        <sphereGeometry args={[980, 48, 32]} />
        <meshBasicMaterial map={map} color={[3.4, 3.3, 3.6]} side={THREE.BackSide} depthTest={false} depthWrite={false} />
      </mesh>
      {PHOTOS.map((p) => <Photo key={p[0]} p={p} />)}
      <points geometry={stars} material={starMat} renderOrder={-8} frustumCulled={false} />
    </group>
  )
}
