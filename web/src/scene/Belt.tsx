import { useMemo, useRef } from 'react'
import { useFrame } from '@react-three/fiber'
import * as THREE from 'three'
import { mergeVertices } from 'three/examples/jsm/utils/BufferGeometryUtils.js'
import { PLANETS } from '../bodies'
import { orbitPath } from '../ephemeris'
import { frame, sim } from '../sim'
import { useStore } from '../store'
import { NOISE } from './glsl'

const INNER = 1540, OUTER = 1860, STOP = 4.75
/** The largest rock, which the autopilot can visit. */
sim.bodies.set('belt', new THREE.Vector3(Math.cos(STOP) * 1690, 6, -Math.sin(STOP) * 1690))

const h = (x: number, y: number, z: number) => { const s = Math.sin(x * 127.1 + y * 311.7 + z * 74.7) * 43758.5453; return s - Math.floor(s) }
function noise(x: number, y: number, z: number) {
  const i = Math.floor(x), j = Math.floor(y), k = Math.floor(z), f = (t: number) => t * t * (3 - 2 * t), u = f(x - i), v = f(y - j), w = f(z - k)
  const L = (a: number, b: number, t: number) => a + (b - a) * t
  return L(L(L(h(i, j, k), h(i + 1, j, k), u), L(h(i, j + 1, k), h(i + 1, j + 1, k), u), v), L(L(h(i, j, k + 1), h(i + 1, j, k + 1), u), L(h(i, j + 1, k + 1), h(i + 1, j + 1, k + 1), u), v), w)
}
/** An irregular, cratered rock of radius about 1. */
export function rock(detail: number, seed: number) {
  let g: THREE.BufferGeometry = new THREE.IcosahedronGeometry(1, detail)
  g.deleteAttribute('uv'); g.deleteAttribute('normal'); g = mergeVertices(g, 1e-5)
  const p = g.attributes.position as THREE.BufferAttribute, v = new THREE.Vector3()
  const pits = Array.from({ length: 9 }, (_, i) => [new THREE.Vector3(h(i, seed, 1) - 0.5, h(i, seed, 2) - 0.5, h(i, seed, 3) - 0.5).normalize(), 0.18 + h(i, seed, 4) * 0.35] as const)
  for (let i = 0; i < p.count; i++) {
    v.fromBufferAttribute(p, i).normalize()
    let r = 0.62 + 0.55 * noise(v.x * 1.4 + seed * 9, v.y * 1.4, v.z * 1.4) + 0.2 * noise(v.x * 3.5, v.y * 3.5 + seed, v.z * 3.5) + 0.07 * noise(v.x * 9, v.y * 9, v.z * 9 + seed)
    for (const [c, s] of pits) { const d = v.distanceTo(c) / s; if (d < 1.25) r -= s * 0.3 * (d < 1 ? 1 - d * d : 0) - s * 0.05 * Math.max(0, 1 - Math.abs(d - 1) * 4) }
    v.multiplyScalar(r); p.setXYZ(i, v.x * 1.15, v.y * 0.85, v.z)
  }
  g.computeVertexNormals()
  return g
}

export function rockMaterial() {
  return new THREE.ShaderMaterial({
    uniforms: { t: { value: 0 }, sun: { value: new THREE.Vector3() } },
    vertexShader: `attribute vec4 spin; uniform float t; varying vec3 vP,vN,vW; varying float tone;
      vec3 rot(vec3 p,vec3 a,float g){ return p*cos(g)+cross(a,p)*sin(g)+a*dot(a,p)*(1.-cos(g)); }
      void main(){ float g=t*spin.w; vP=position; tone=fract(spin.x*7.31); vec4 w=modelMatrix*instanceMatrix*vec4(rot(position,spin.xyz,g),1.);
        vN=normalize(mat3(modelMatrix)*mat3(instanceMatrix)*rot(normal,spin.xyz,g)); vW=w.xyz; gl_Position=projectionMatrix*viewMatrix*w; }`,
    fragmentShader: `uniform vec3 sun; varying vec3 vP,vN,vW; varying float tone; ${NOISE}
      void main(){ vec3 S=normalize(sun-vW); float e=fbm(vP*9.); 
        vec3 N=normalize(normalize(vN)+(fbm(vP*9.+3.)-.5)*.5*normalize(cross(vN,vec3(.3,1.,.2)))+(e-.5)*.4*normalize(cross(vN,vec3(1.,.2,.4))));
        float l=max(dot(N,S),0.)*smoothstep(-.05,.15,dot(normalize(vN),S));
        vec3 c=mix(vec3(.20,.18,.165),vec3(.36,.31,.26),tone)*(.55+.9*e);
        gl_FragColor=vec4(c*(l*2.3+.012),1.);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }`,
  })
}

export function Belt() {
  const high = useStore((s) => s.quality) !== 'low'
  const { meshes, mat, dust, dustMat } = useMemo(() => {
    let s = 91; const rnd = () => ((s = (s * 16807) % 2147483647) / 2147483647)
    const mat = rockMaterial(), SECT = 12, meshes: THREE.InstancedMesh[] = [], m = new THREE.Matrix4(), q = new THREE.Quaternion(), e = new THREE.Euler()
    const make = (geo: THREE.BufferGeometry, n: number, sector: number, size: () => number) => {
      const g = geo.clone(), spin = new Float32Array(n * 4), im = new THREE.InstancedMesh(g, mat, n)
      for (let i = 0; i < n; i++) {
        const a = ((sector + rnd()) / SECT) * Math.PI * 2, r = INNER + (OUTER - INNER) * (rnd() + rnd()) / 2, k = size()
        m.compose(new THREE.Vector3(Math.cos(a) * r, (rnd() + rnd() - 1) * 46, -Math.sin(a) * r), q.setFromEuler(e.set(rnd() * 6, rnd() * 6, rnd() * 6)), new THREE.Vector3(k, k * (0.7 + rnd() * 0.5), k))
        im.setMatrixAt(i, m)
        const v = new THREE.Vector3(rnd() - 0.5, rnd() - 0.5, rnd() - 0.5).normalize(); spin.set([v.x, v.y, v.z, (rnd() - 0.5) * 0.3], i * 4)
      }
      g.setAttribute('spin', new THREE.InstancedBufferAttribute(spin, 4)); im.computeBoundingSphere(); meshes.push(im)
      return im
    }
    const small = [rock(high ? 3 : 2, 1), rock(high ? 3 : 2, 2), rock(high ? 3 : 2, 3)], big = [rock(high ? 14 : 6, 4), rock(high ? 14 : 6, 5)]
    for (let k = 0; k < SECT; k++) {
      small.forEach((g) => make(g, high ? 90 : 26, k, () => 0.35 + Math.pow(rnd(), 4) * 3))
      make(big[k % 2], high ? 12 : 5, k, () => 2 + rnd() * 3)
    }
    // A denser cluster around the stop that the autopilot flies to.
    const at = sim.bodies.get('belt')!
    const near = make(big[0], high ? 26 : 10, 0, () => 1)
    for (let i = 0; i < near.count; i++) {
      const k = i ? 0.3 + Math.pow(rnd(), 2) * 2.6 : 7, d = i ? 13 + rnd() * 42 : 0, a = rnd() * 6.28
      m.compose(new THREE.Vector3(Math.cos(a) * d, i ? (rnd() - 0.5) * 24 : 0, Math.sin(a) * d).add(at), q.setFromEuler(e.set(rnd() * 6, rnd() * 6, 0)), new THREE.Vector3(k, k, k)); near.setMatrixAt(i, m)
    }
    near.computeBoundingSphere()
    const n = high ? 14000 : 5000, pos = new Float32Array(n * 3)
    for (let i = 0; i < n; i++) { const a = rnd() * 6.2832, r = INNER - 20 + (OUTER - INNER + 40) * (rnd() + rnd()) / 2; pos.set([Math.cos(a) * r, (rnd() + rnd() - 1) * 55, -Math.sin(a) * r], i * 3) }
    const dust = new THREE.BufferGeometry(); dust.setAttribute('position', new THREE.BufferAttribute(pos, 3))
    const dustMat = new THREE.PointsMaterial({ color: '#a8967f', size: 1.3, sizeAttenuation: false, transparent: true, opacity: 0.34, depthWrite: false })
    return { meshes, mat, dust, dustMat }
  }, [high])
  const group = useRef<THREE.Group>(null!)
  useFrame(({ clock }) => { mat.uniforms.t.value = clock.elapsedTime; group.current.position.copy(frame.origin).negate(); mat.uniforms.sun.value.copy(group.current.position) })
  return <group ref={group}>{meshes.map((o, i) => <primitive key={i} object={o} />)}<points geometry={dust} material={dustMat} /></group>
}

/** Each planet's real path over one full orbit. */
export function Orbits() {
  const real = useStore((s) => s.scale) === 'true'
  const { lines, mat } = useMemo(() => {
    const mat = new THREE.ShaderMaterial({
      transparent: true, depthWrite: false, uniforms: { o: { value: frame.origin }, K: { value: 1 }, near: { value: 1 } },
      vertexShader: `uniform vec3 o; uniform float K,near; void main(){ vec3 c=cameraPosition, r=(position-o)*K-c; float d=length(r); r*=d>near?near*(1.+log(d/near))/d:1.; gl_Position=projectionMatrix*viewMatrix*vec4(r+c,1.); }`,
      fragmentShader: `void main(){ gl_FragColor=vec4(.42,.64,.84,.17);
        #include <colorspace_fragment>
      }`,
    })
    const lines = PLANETS.map((b) => { const l = new THREE.Line(new THREE.BufferGeometry().setFromPoints(orbitPath(b, sim.ms, real, 720)), mat); l.frustumCulled = false; return l })
    return { lines, mat }
  }, [real])
  useFrame(() => { mat.uniforms.K.value = frame.K; mat.uniforms.near.value = frame.near })
  return <>{lines.map((l, i) => <primitive key={i} object={l} />)}</>
}
