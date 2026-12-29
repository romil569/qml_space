import { useMemo, useRef } from 'react'
import { useFrame } from '@react-three/fiber'
import { useGLTF } from '@react-three/drei'
import * as THREE from 'three'
import { deepById } from '../deep'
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

type Skin = 'tiles' | 'blanket' | 'panel'
/** Adds surface detail that the source textures are too small to hold: tiles, quilted blankets, seams and light wear. */
function detail(m: THREE.MeshStandardMaterial, skin: Skin) {
  m.onBeforeCompile = (s) => {
    s.vertexShader = s.vertexShader.replace('#include <common>', '#include <common>\nvarying vec3 vOP,vON;').replace('#include <begin_vertex>', '#include <begin_vertex>\nvOP=position; vON=normal;')
    s.fragmentShader = s.fragmentShader.replace('#include <common>', `#include <common>
      varying vec3 vOP,vON; ${NOISE}
      vec2 face(){ vec3 a=abs(vON); return a.z>a.y&&a.z>a.x?vOP.xy:a.y>a.x?vOP.xz:vOP.yz; }
      // Returns seam depth and a random tone per cell.
      vec2 grid(vec2 p,vec2 size,float w){ vec2 g=p/size; g.x+=.5*mod(floor(g.y),2.); vec2 f=fract(g),d=min(f,1.-f)*size, e=fwidth(p);
        float px=max(e.x,e.y), line=1.-smoothstep(w*.5,w*.5+px*1.2+.001,min(d.x,d.y)); return vec2(line*min(1.,w*1.6/px),h3(vec3(floor(g),3.))-.5); }
      vec3 bumpy(vec3 vp,vec3 n,float h,float fd){ vec3 sx=dFdx(vp),sy=dFdy(vp),r1=cross(sy,n),r2=cross(n,sx); float det=dot(sx,r1)*fd; vec3 g=sign(det)*(dFdx(h)*r1+dFdy(h)*r2); return normalize(abs(det)*n-g); }
      float seamH=0.,toneR=0.;`)
      .replace('#include <map_fragment>', `#include <map_fragment>
      { vec2 p=face(); ${skin === 'tiles' ? 'p=mat2(.7071,-.7071,.7071,.7071)*p; vec2 a=grid(p,vec2(6.),.5), b=grid(p,vec2(24.),.9);' : skin === 'blanket' ? 'vec2 a=grid(p,vec2(12.),.5), b=grid(p,vec2(48.,36.),1.);' : 'vec2 a=grid(p,vec2(23.,60.),.45), b=grid(p,vec2(184.,64.),1.5);'}
        float dk=dot(diffuseColor.rgb,vec3(.333)); diffuseColor.rgb=mix(vec3(dk),diffuseColor.rgb,smoothstep(.03,.22,dk));
        float grime=fbm(vec3(vOP.x*.012,vOP.yz*.05)), streak=fbm(vec3(vOP.x*.006,vOP.y*.16,vOP.z*.16));
        float fade=1.-smoothstep(1.5,7.,max(fwidth(p.x),fwidth(p.y)));
        seamH=max(a.x*.6,b.x); toneR=a.y*fade+b.y*.7;
        diffuseColor.rgb*=1.+toneR*${skin === 'tiles' ? '.42' : '.10'}; diffuseColor.rgb*=1.-seamH*${skin === 'tiles' ? '-.6' : '.42'};
        diffuseColor.rgb*=${skin === 'tiles' ? '.75+.6*grime' : 'mix(vec3(.80,.78,.75),vec3(1.),smoothstep(.22,.62,grime*.6+streak*.4))'}; }`)
      .replace('#include <roughnessmap_fragment>', `#include <roughnessmap_fragment>
      roughnessFactor=clamp(roughnessFactor+toneR*.22+seamH*.2,.12,1.);`)
      .replace('#include <normal_fragment_maps>', `#include <normal_fragment_maps>
      normal=bumpy(-vViewPosition,normal,(-seamH*.5${skin === 'blanket' ? '+.22*sin(face().x*.52)*sin(face().y*.52)*(1.-smoothstep(1.,3.,fwidth(face().x)))' : ''}+toneR*.12)*${SCALE.toExponential(3)},faceDirection);`)
  }
  m.customProgramCacheKey = () => `skin-${skin}`
}
/** How each named part of the NASA model is built on the real orbiter. */
const LOOK: [RegExp, Partial<{ color: string; metalness: number; roughness: number; env: number; skin: Skin }>][] = [
  [/glass/, { color: '#05080d', metalness: 0.2, roughness: 0.05, env: 1.6 }],
  [/^belly/, { color: '#17191b', roughness: 0.5, skin: 'tiles' }],
  [/nose tip/, { color: '#6d6a66', roughness: 0.55 }],
  [/shut-bay-win|evarail|handrail|cargo/, { metalness: 0.55, roughness: 0.42, env: 0.8 }],
  [/wing|tail|OMS|side|nose top|cockpit|eng/, { roughness: 0.78, skin: 'blanket' }],
]
function prepare(src: THREE.Object3D, tint?: (m: THREE.MeshStandardMaterial) => void) {
  const o = src.clone(true), sides: THREE.MeshStandardMaterial[] = []
  o.traverse((c) => {
    const mesh = c as THREE.Mesh
    if (!mesh.isMesh) return
    mesh.castShadow = mesh.receiveShadow = true
    const m = (mesh.material as THREE.MeshStandardMaterial).clone(), look = LOOK.find(([r]) => r.test(m.name))?.[1] ?? {}
    m.metalness = look.metalness ?? 0; m.roughness = look.roughness ?? 0.7; m.side = THREE.DoubleSide; m.shadowSide = THREE.DoubleSide
    if (look.color) m.color.set(look.color)
    if (m.map) m.map.anisotropy = 16
    m.envMapIntensity = look.env ?? 0.5
    if (look.skin) detail(m, look.skin)
    tint?.(m)
    mesh.material = m
    if (/^side (stb|prt)$/.test(m.name)) sides.push(m)
  })
  // The source file has the two fuselage sides swapped, which mirrors the lettering.
  if (sides.length === 2) [sides[0].map, sides[1].map] = [sides[1].map, sides[0].map]
  return o
}

/** Small steering thrusters. Positions are in the model's own units; `on` says when each group fires. */
const at = (x: number, y: number, z: number) => new THREE.Vector3(-y, z, -x).multiplyScalar(SCALE)
type Jets = typeof sim.jet
const JETS: { p: THREE.Vector3; d: THREE.Vector3; on: (j: Jets) => number }[] = [
  { p: at(610, 56, -8), d: new THREE.Vector3(-1, 0.1, 0), on: (j) => j.yaw }, { p: at(610, -56, -8), d: new THREE.Vector3(1, 0.1, 0), on: (j) => -j.yaw },
  { p: at(-545, -154, 62), d: new THREE.Vector3(1, 0, 0), on: (j) => j.yaw }, { p: at(-545, 154, 62), d: new THREE.Vector3(-1, 0, 0), on: (j) => -j.yaw },
  { p: at(625, 14, 34), d: new THREE.Vector3(-0.1, 1, 0), on: (j) => j.pitch }, { p: at(625, -14, 34), d: new THREE.Vector3(0.1, 1, 0), on: (j) => j.pitch },
  { p: at(600, 50, -40), d: new THREE.Vector3(-0.5, -1, 0), on: (j) => -j.pitch }, { p: at(600, -50, -40), d: new THREE.Vector3(0.5, -1, 0), on: (j) => -j.pitch },
  { p: at(-540, -135, 24), d: new THREE.Vector3(0.3, -1, 0), on: (j) => Math.max(j.pitch, -j.roll * 0.7) }, { p: at(-540, 135, 24), d: new THREE.Vector3(-0.3, -1, 0), on: (j) => Math.max(j.pitch, j.roll * 0.7) },
  { p: at(-540, -128, 104), d: new THREE.Vector3(0.2, 1, 0), on: (j) => Math.max(-j.pitch, j.roll * 0.7) }, { p: at(-540, 128, 104), d: new THREE.Vector3(-0.2, 1, 0), on: (j) => Math.max(-j.pitch, -j.roll * 0.7) },
  { p: at(690, 26, 10), d: new THREE.Vector3(-0.3, 0.25, -1), on: (j) => j.brake }, { p: at(690, -26, 10), d: new THREE.Vector3(0.3, 0.25, -1), on: (j) => j.brake },
]
function Puffs() {
  const N = 700, next = useRef(0)
  const { geo, mat, vel, life } = useMemo(() => {
    const geo = new THREE.BufferGeometry(); geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(N * 3), 3)); geo.setAttribute('age', new THREE.BufferAttribute(new Float32Array(N).fill(1), 1))
    const mat = new THREE.ShaderMaterial({
      transparent: true, depthWrite: false, uniforms: { h: { value: 800 } },
      vertexShader: `attribute float age; uniform float h; varying float a; void main(){ a=age; vec4 p=modelViewMatrix*vec4(position,1.); gl_Position=age>=1.?vec4(0.,0.,9.,1.):projectionMatrix*p; gl_PointSize=(.006+.085*pow(age,.7))*h/-p.z; }`,
      fragmentShader: `varying float a; void main(){ float r=length(gl_PointCoord-.5)*2.; float s=exp(-r*r*3.5)*(1.-smoothstep(.7,1.,r)); gl_FragColor=vec4(vec3(.86,.92,1.),s*pow(1.-a,2.2)*.24);
        #include <colorspace_fragment>
      }`,
    })
    return { geo, mat, vel: new Float32Array(N * 3), life: new Float32Array(N).fill(1) }
  }, [])
  useFrame(({ gl, camera, clock }, raw) => {
    const dt = Math.min(raw, 0.05), P = geo.attributes.position as THREE.BufferAttribute, A = geo.attributes.age as THREE.BufferAttribute
    mat.uniforms.h.value = gl.domElement.height / (2 * Math.tan(((camera as THREE.PerspectiveCamera).fov * Math.PI) / 360))
    for (let i = 0; i < N; i++) { if (life[i] >= 1) continue; life[i] = Math.min(1, life[i] + dt / 0.42); for (let k = 0; k < 3; k++) P.array[i * 3 + k] += vel[i * 3 + k] * dt; A.array[i] = life[i] }
    JETS.forEach((j, n) => {
      const power = Math.min(1, j.on(sim.jet) * 2.2)
      if (power < 0.12 || Math.sin(clock.elapsedTime * 58 + n) < -0.35) return // the real jets fire in short pulses
      for (let c = 0; c < Math.ceil(power * 5 * dt * 60); c++) {
        const i = next.current = (next.current + 1) % N, s = 0.75 + Math.random() * 0.5
        life[i] = Math.random() * 0.08; A.array[i] = life[i]
        for (let k = 0; k < 3; k++) { const v = (j.d.getComponent(k) + (Math.random() - 0.5) * 0.34) * s; vel[i * 3 + k] = v; P.array[i * 3 + k] = j.p.getComponent(k) + v * dt * Math.random() }
      }
    })
    P.needsUpdate = A.needsUpdate = true
  })
  return <points geometry={geo} material={mat} frustumCulled={false} renderOrder={6} />
}

/** Streaks of light during autopilot trips. Purely for show, like the boost. */
function Warp() {
  const { lines, mat } = useMemo(() => {
    const n = 520, pos = new Float32Array(n * 6), end = new Float32Array(n * 2)
    for (let i = 0; i < n; i++) { const a = Math.random() * 6.2832, r = 2.2 + Math.pow(Math.random(), 0.7) * 34, z = Math.random() * 260; for (const e of [0, 1]) { pos.set([Math.cos(a) * r, Math.sin(a) * r, z], (i * 2 + e) * 3); end[i * 2 + e] = e } }
    const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(pos, 3)); g.setAttribute('end', new THREE.BufferAttribute(end, 1))
    const mat = new THREE.ShaderMaterial({
      transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, uniforms: { t: { value: 0 }, k: { value: 0 } },
      vertexShader: `attribute float end; uniform float t,k; varying float a; void main(){ vec3 p=position; float z=mod(p.z+t,260.)-220.; a=smoothstep(-220.,-120.,z)*(1.-end)*(.4+.6*fract(p.x*13.7)); p.z=z+end*-26.*k; gl_Position=projectionMatrix*modelViewMatrix*vec4(p,1.); }`,
      fragmentShader: `uniform float k; varying float a; void main(){ gl_FragColor=vec4(vec3(.62,.8,1.)*a*k*1.1,1.);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }`,
    })
    const lines = new THREE.LineSegments(g, mat); lines.frustumCulled = false; lines.renderOrder = 7
    return { lines, mat }
  }, [])
  useFrame((_, dt) => { const k = mat.uniforms.k; k.value += (sim.warp - k.value) * Math.min(1, dt * 4); mat.uniforms.t.value += dt * 190 * k.value; lines.visible = k.value > 0.01; lines.quaternion.copy(sim.quat) })
  return <primitive object={lines} />
}

export function Shuttle() {
  const [body, eng, rcs, prt, stb] = useGLTF(FILES, false).map((g) => g.scene)
  const view = useStore((s) => (s.eventId !== null ? 'away' : s.view)), high = useStore((s) => s.quality) !== 'low', ultra = useStore((s) => s.quality) === 'ultra'
  const group = useRef<THREE.Group>(null!), sunLight = useRef<THREE.DirectionalLight>(null!), burn = useRef<THREE.PointLight>(null!)
  const metal = (m: THREE.MeshStandardMaterial) => { m.color.set('#77706a'); m.metalness = 0.9; m.roughness = 0.34; m.envMapIntensity = 1 }
  const white = (m: THREE.MeshStandardMaterial) => { m.color.set('#dedcd8'); m.roughness = 0.5; detail(m, 'panel') }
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
  // The two orbital manoeuvring engines burn almost invisibly in vacuum: a faint, short, pale plume.
  const omsPlume = useMemo(() => { const m = plume.clone(); m.uniforms = { t: plume.uniforms.t, k: { value: 0 } }; m.fragmentShader = m.fragmentShader.replace('vec3(.32,.5,1.),vec3(1.,.9,.82)', 'vec3(.62,.66,.78),vec3(1.,.78,.55)').replace('a*3.2', 'a*.62'); return m }, [plume])
  const disc = useMemo(() => new THREE.ShaderMaterial({
    uniforms: { k: plume.uniforms.k }, vertexShader: `varying vec2 p; void main(){ p=uv*2.-1.; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.); }`,
    fragmentShader: `uniform float k; varying vec2 p; void main(){ float r=length(p); float e=exp(-r*r*2.4);
      gl_FragColor=vec4(vec3(.35,.55,1.3)*(.04+k*1.2)*e*2.+vec3(1.,.9,.8)*pow(e,4.)*k*2.5+vec3(.012),1.);
      #include <tonemapping_fragment>
      #include <colorspace_fragment>
    }`,
  }), [plume])
  const shine = useRef<THREE.DirectionalLight>(null!)
  const plumes = useRef<(THREE.Group | null)[]>([])
  const target = useMemo(() => new THREE.Object3D(), [])
  useFrame((_, dt) => {
    group.current.quaternion.copy(sim.quat); group.current.visible = !sim.hide
    const k = plume.uniforms.k, o = omsPlume.uniforms.k, sci = sim.autopilot ? sim.warp * 1.2 : sim.boost ? sim.throttle * 1.3 : 0
    k.value += (sci - k.value) * Math.min(1, dt * 4)
    o.value += ((sim.autopilot && !sim.warp ? 0.8 : sci > 0.05 ? 0 : sim.throttle) - o.value) * Math.min(1, dt * 6)
    plumes.current.forEach((g) => { if (g) g.visible = k.value > 0.02 })
    plume.uniforms.t.value += dt
    burn.current.intensity = k.value * 0.5
    const at = view === 'away' ? sim.bodies.get('earth')! : sim.pos
    sunLight.current.position.copy(at).normalize().multiplyScalar(-4)
    // Sunlight bounced off the nearest body: its colour, how much of the sky it fills, and how much of its day side we see.
    const p = sim.bodies.get(sim.nearest)!, R = radius(sim.nearest, useStore.getState().scale === 'true'), d = sim.pos.clone().sub(p), far = d.length()
    const phase = 0.5 - 0.5 * d.normalize().dot(p.clone().normalize())
    shine.current.position.copy(d).multiplyScalar(-4)
    shine.current.color.set(SHINE[sim.nearest] ?? '#9a948c')
    shine.current.intensity = sim.nearest === 'sun' || sim.nearest === 'belt' ? 0 : 3.4 * phase * phase * Math.min(1, (R / far) ** 2 * 1.2)
    const glow = deepById.get(sim.nearest)
    if (glow) { shine.current.color.set(glow.glow); shine.current.intensity = 1.5 * (1 - THREE.MathUtils.smoothstep(far / R, 2.5, 9)) } // the soft glow of the gas ahead
    target.updateMatrixWorld()
  })
  return (
    <>
      <directionalLight ref={sunLight} target={target} intensity={5.6} color="#fff8f0" castShadow={high}
        shadow-mapSize={ultra ? [4096, 4096] : [2048, 2048]} shadow-bias={-0.0003} shadow-normalBias={0.0012} shadow-radius={2}
        shadow-camera-left={-0.62} shadow-camera-right={0.62} shadow-camera-top={0.62} shadow-camera-bottom={-0.62} shadow-camera-near={1} shadow-camera-far={7} />
      <directionalLight ref={shine} target={target} color="#9cc4ff" />
      <primitive object={target} />
      <Warp />
      <group ref={group}>
        <group visible={view === 'chase'} matrixAutoUpdate={false} matrix={AXES.clone().scale(new THREE.Vector3(SCALE, SCALE, SCALE))}>
          <primitive object={parts.body} />
          {parts.main.map((o, i) => <primitive key={i} object={o} position={MAIN[i]} />)}
          {parts.oms.map((o, i) => <primitive key={i} object={o} position={OMS[i]} />)}
          {parts.doors.map((o, i) => <primitive key={i} object={o} position={[0, 0, 21]} rotation={[Math.PI / 2, 0, 0]} />)}
          {MAIN.map((p, i) => (
            <group key={i} position={[p[0] - 86, p[1], p[2]]} rotation={[0, 0, Math.PI / 2]}>
              <mesh material={disc} rotation={[-Math.PI / 2, 0, 0]} position={[0, -6, 0]}><circleGeometry args={[38, 32]} /></mesh>
              <group ref={(g) => { plumes.current[i] = g }}>
                <mesh material={plume} position={[0, 230, 0]} rotation={[Math.PI, 0, 0]}><cylinderGeometry args={[42, 14, 460, 32, 1, true]} /></mesh>
                <mesh material={plume} position={[0, 130, 0]} rotation={[Math.PI, 0, 0]}><cylinderGeometry args={[26, 4, 260, 24, 1, true]} /></mesh>
              </group>
            </group>
          ))}
          {OMS.map((p, i) => (
            <group key={i} position={[p[0] - 58, p[1], p[2]]} rotation={[0, 0, Math.PI / 2]}>
              <mesh material={omsPlume} position={[0, 60, 0]} rotation={[Math.PI, 0, 0]}><cylinderGeometry args={[17, 34, 120, 28, 1, true]} /></mesh>
              <mesh material={omsPlume} position={[0, 38, 0]} rotation={[Math.PI, 0, 0]}><cylinderGeometry args={[10, 15, 76, 24, 1, true]} /></mesh>
            </group>
          ))}
        </group>
        {view === 'chase' && <Puffs />}
        <pointLight visible={view === 'chase'} ref={burn} position={[0, 0.03, 0.52]} color="#8fb4ff" distance={2} decay={2} />
      </group>
    </>
  )
}
FILES.forEach((f) => useGLTF.preload(f, false))
