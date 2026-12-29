import { useMemo, useRef } from 'react'
import { useFrame } from '@react-three/fiber'
import { useGLTF } from '@react-three/drei'
import * as THREE from 'three'
import { radius } from '../ephemeris'
import { sim } from '../sim'
import { useStore } from '../store'
import { NOISE } from './glsl'

const FILES = ['shuttle', 'shuttle_eng', 'shuttle_rcs', 'shuttle_door_prt', 'shuttle_door_stb'].map((f) => `/models/${f}.glb`)
/** Model units per scene unit: the orbiter is 1471 units long. */
const SCALE = 0.95 / 1471
/** NASA's model points along +X with +Z up. The scene flies along -Z with +Y up. */
const AXES = new THREE.Matrix4().makeBasis(new THREE.Vector3(0, 0, -1), new THREE.Vector3(-1, 0, 0), new THREE.Vector3(0, 1, 0))
const MAIN: [number, number, number][] = [[-522, 0, 62], [-535, 56, -42], [-535, -56, -42]]
const OMS: [number, number, number][] = [[-512, 92, 88], [-512, -92, 88]]

const SHINE: Record<string, string> = { earth: '#8fbcff', mars: '#e08a5a', venus: '#f5deb0', jupiter: '#e2c8a4', saturn: '#e8d6a8', uranus: '#a4e2ea', neptune: '#6a8cff', titan: '#d9954a' }

function prepare(src: THREE.Object3D, tint?: (m: THREE.MeshStandardMaterial) => void) {
  const o = src.clone(true), sides: THREE.MeshStandardMaterial[] = []
  o.traverse((c) => {
    const mesh = c as THREE.Mesh
    if (!mesh.isMesh) return
    mesh.castShadow = mesh.receiveShadow = true
    const m = (mesh.material as THREE.MeshStandardMaterial).clone()
    const glass = /glass/.test(m.name)
    m.metalness = glass ? 0.2 : 0.02; m.roughness = glass ? 0.06 : 0.62; m.side = THREE.DoubleSide
    if (glass) m.color.set('#05080d')
    if (m.map) m.map.anisotropy = 8
    m.envMapIntensity = glass ? 1.6 : 0.55
    tint?.(m)
    mesh.material = m
    if (/^side (stb|prt)$/.test(m.name)) sides.push(m)
  })
  // The source file has the two fuselage sides swapped, which mirrors the lettering.
  if (sides.length === 2) [sides[0].map, sides[1].map] = [sides[1].map, sides[0].map]
  return o
}

export function Shuttle() {
  const [body, eng, rcs, prt, stb] = useGLTF(FILES, false).map((g) => g.scene)
  const view = useStore((s) => (s.eventId !== null ? 'away' : s.view)), high = useStore((s) => s.quality) !== 'low'
  const group = useRef<THREE.Group>(null!), sunLight = useRef<THREE.DirectionalLight>(null!), burn = useRef<THREE.PointLight>(null!)
  const metal = (m: THREE.MeshStandardMaterial) => { m.color.set('#6d6862'); m.metalness = 0.85; m.roughness = 0.38 }
  const white = (m: THREE.MeshStandardMaterial) => { m.color.set('#dcdad5') }
  const parts = useMemo(() => ({
    body: prepare(body), main: MAIN.map(() => prepare(eng, metal)), oms: OMS.map(() => prepare(rcs, metal)),
    doors: [prepare(prt, white), prepare(stb, white)],
  }), [body, eng, rcs, prt, stb])
  const plume = useMemo(() => new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide,
    uniforms: { t: { value: 0 }, k: { value: 0 } },
    vertexShader: `varying vec2 u; varying float f; void main(){ u=uv; vec4 p=modelViewMatrix*vec4(position,1.); vec3 n=normalize(normalMatrix*normal); f=abs(dot(n,normalize(-p.xyz))); gl_Position=projectionMatrix*p; }`,
    fragmentShader: `uniform float t,k; varying vec2 u; varying float f; ${NOISE}
      void main(){ float x=1.-u.y; float n=fbm(vec3(u.x*8.,x*5.-t*9.,t*2.)); float dia=.7+.5*pow(.5+.5*sin(x*34.),3.)*exp(-x*3.);
        float a=pow(1.-x,1.7)*pow(f,1.4)*(.55+.8*n)*dia*k; gl_FragColor=vec4(mix(vec3(.32,.5,1.),vec3(1.,.9,.82),exp(-x*7.))*a*3.2,1.);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }`,
  }), [])
  const disc = useMemo(() => new THREE.ShaderMaterial({
    uniforms: { k: plume.uniforms.k }, vertexShader: `varying vec2 p; void main(){ p=uv*2.-1.; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.); }`,
    fragmentShader: `uniform float k; varying vec2 p; void main(){ float r=length(p); float e=exp(-r*r*2.4);
      gl_FragColor=vec4(vec3(.35,.55,1.3)*(.04+k*1.2)*e*2.+vec3(1.,.9,.8)*pow(e,4.)*k*2.5+vec3(.012),1.);
      #include <tonemapping_fragment>
      #include <colorspace_fragment>
    }`,
  }), [plume])
  const shine = useRef<THREE.DirectionalLight>(null!)
  const target = useMemo(() => new THREE.Object3D(), [])
  useFrame((_, dt) => {
    group.current.quaternion.copy(sim.quat)
    const want = sim.autopilot > 0 ? 1.25 : 0.04 + sim.throttle * (sim.boost ? 1.35 : 0.85)
    const k = plume.uniforms.k
    k.value += (want - k.value) * Math.min(1, dt * 4)
    plume.uniforms.t.value += dt
    burn.current.intensity = k.value * 0.5
    const at = view === 'away' ? sim.bodies.get('earth')! : sim.pos
    sunLight.current.position.copy(at).normalize().multiplyScalar(-4)
    // Sunlight bounced off the nearest body: its colour, how much of the sky it fills, and how much of its day side we see.
    const p = sim.bodies.get(sim.nearest)!, R = radius(sim.nearest, useStore.getState().scale === 'true'), d = sim.pos.clone().sub(p), far = d.length()
    const phase = 0.5 - 0.5 * d.normalize().dot(p.clone().normalize())
    shine.current.position.copy(d).multiplyScalar(-4)
    shine.current.color.set(SHINE[sim.nearest] ?? '#9a948c')
    shine.current.intensity = sim.nearest === 'sun' || sim.nearest === 'belt' ? 0 : 2.6 * phase * phase * Math.min(1, (R / far) ** 2 * 1.2)
    target.updateMatrixWorld()
  })
  return (
    <>
      <directionalLight ref={sunLight} target={target} intensity={3.1} color="#fff4e6" castShadow={high}
        shadow-mapSize={[2048, 2048]} shadow-bias={-0.0004} shadow-normalBias={0.002}
        shadow-camera-left={-0.8} shadow-camera-right={0.8} shadow-camera-top={0.8} shadow-camera-bottom={-0.8} shadow-camera-near={1} shadow-camera-far={7} />
      <directionalLight ref={shine} target={target} color="#9cc4ff" />
      <primitive object={target} />
      <group ref={group}>
        <group visible={view === 'chase'} matrixAutoUpdate={false} matrix={AXES.clone().scale(new THREE.Vector3(SCALE, SCALE, SCALE))}>
          <primitive object={parts.body} />
          {parts.main.map((o, i) => <primitive key={i} object={o} position={MAIN[i]} />)}
          {parts.oms.map((o, i) => <primitive key={i} object={o} position={OMS[i]} />)}
          {parts.doors.map((o, i) => <primitive key={i} object={o} position={[0, 0, 21]} rotation={[Math.PI / 2, 0, 0]} />)}
          {MAIN.map((p, i) => (
            <group key={i} position={[p[0] - 86, p[1], p[2]]} rotation={[0, 0, Math.PI / 2]}>
              <mesh material={disc} rotation={[-Math.PI / 2, 0, 0]} position={[0, -6, 0]}><circleGeometry args={[38, 32]} /></mesh>
              <mesh material={plume} position={[0, 230, 0]} rotation={[Math.PI, 0, 0]}><cylinderGeometry args={[42, 14, 460, 32, 1, true]} /></mesh>
              <mesh material={plume} position={[0, 130, 0]} rotation={[Math.PI, 0, 0]}><cylinderGeometry args={[26, 4, 260, 24, 1, true]} /></mesh>
            </group>
          ))}
        </group>
        <pointLight visible={view === 'chase'} ref={burn} position={[0, 0.03, 0.52]} color="#8fb4ff" distance={2} decay={2} />
      </group>
    </>
  )
}
FILES.forEach((f) => useGLTF.preload(f, false))
