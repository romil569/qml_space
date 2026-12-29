import { useEffect, useMemo, useRef, useState } from 'react'
import { useFrame } from '@react-three/fiber'
import * as THREE from 'three'
import { DEEP, deepById, type Deep as D } from '../deep'
import { deepHeight, deepTurn, eyeOf } from '../deepmath'
import { frame, project, sim } from '../sim'
import { useStore } from '../store'
import { expo } from './Sky'
import { blank, loadTexture } from './textures'

/** Smooth, tiling 3D noise that breaks the gas into wisps. */
const cloud = (() => {
  const n = 32, v = new Float32Array(n ** 3)
  let s = 7; const r = () => (s = (s * 16807) % 2147483647) / 2147483647
  for (let o = 0, f = 4, a = 0.55; o < 3; o++, f *= 2, a *= 0.5) {
    const g = Float32Array.from({ length: f ** 3 }, r), G = (x: number, y: number, z: number) => g[(x % f) + (y % f) * f + (z % f) * f * f]
    for (let z = 0, i = 0; z < n; z++) for (let y = 0; y < n; y++) for (let x = 0; x < n; x++, i++) {
      const p = [x, y, z].map((c) => (c * f) / n), [X, Y, Z] = p.map(Math.floor), [u, w, q] = p.map((c) => { const t = c - Math.floor(c); return t * t * (3 - 2 * t) }), m = THREE.MathUtils.lerp
      v[i] += a * m(m(m(G(X, Y, Z), G(X + 1, Y, Z), u), m(G(X, Y + 1, Z), G(X + 1, Y + 1, Z), u), w), m(m(G(X, Y, Z + 1), G(X + 1, Y, Z + 1), u), m(G(X, Y + 1, Z + 1), G(X + 1, Y + 1, Z + 1), u), w), q)
    }
  }
  const t = new THREE.Data3DTexture(Uint8Array.from(v, (x) => x * 255), n, n, n)
  t.format = THREE.RedFormat; t.minFilter = t.magFilter = THREE.LinearFilter; t.wrapS = t.wrapT = t.wrapR = THREE.RepeatWrapping; t.unpackAlignment = 1; t.needsUpdate = true
  return t
})()

/** How solid the cloud is, how much loose haze surrounds it, and how thick the glowing skin is, by kind. */
const LOOK = { nebula: [0.94, 3.4, 0.07], shell: [0.75, 1, 0.09], disc: [0.8, 0.6, 0.07], group: [0.85, 0, 0.05], field: [0.85, 0, 0.04] } as const

const VERT = `varying vec3 vP; void main(){ vP=position; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.); }`
/**
 * Marches through a box of space. The photo is projected into it from the arrival point, and a depth map says how far away each part sits.
 * From the arrival point every ray meets the photo unchanged. From anywhere else near parts slide over far ones, and you can fly through the gas.
 */
const FRAG = `
uniform sampler2D map,dm; uniform highp sampler3D cloud; uniform vec3 eye,box; uniform vec2 pic; uniform float E,Z,gain,px,texH,steps,seed; uniform vec3 look; varying vec3 vP;
vec2 toUv(vec3 p){ float s=E/max(E-p.z,.05); return p.xy*s/pic+.5; }
void main(){
  vec3 rd=normalize(vP-eye), inv=1./(rd+vec3(equal(rd,vec3(0.)))*1e-6), a=(-box-eye)*inv, b=(box-eye)*inv, lo=min(a,b), hi=max(a,b);
  float t0=max(max(lo.x,max(lo.y,lo.z)),.02), t1=min(hi.x,min(hi.y,hi.z)); if(t1<=t0) discard;
  float n=steps, dt=(t1-t0)/n, j=fract(52.9829189*fract(dot(gl_FragCoord.xy,vec2(.06711056,.00583715))));
  vec3 col=vec3(0.); float T=1., th=look.z, uP=0., dP=0.; vec2 qP=vec2(0.); float fP=0.; bool has=false;
  for(int i=0;i<STEPS;i++){
    if(float(i)>n||T<.02) break;
    float t=min(t0+dt*(float(i)+(i==0?0.:j-.5)),t1); vec3 p=eye+rd*t;
    if(p.z>E-.06){ has=false; continue; }
    vec2 uv=toUv(p); vec4 dd=textureLod(dm,uv,0.); float inside=step(max(abs(uv.x-.5),abs(uv.y-.5)),.5), d=dd.r, z=p.z/Z+.5;
    float f=d-z, u=clamp(f/th+.5,0.,1.); u=u*u*(3.-2.*u);
    if(has&&inside>0.){
      float w=abs(u-uP), steep=smoothstep(.34,.08,abs(d-dP));
      if(w*steep>.002){
        vec2 q=mix(qP,uv,clamp(fP/(abs(fP-f)<1e-5?1e-5:fP-f),0.,1.)); float lod=max(0.,log2(t*px*texH*E/max(E-p.z,.05)));
        vec3 c=textureLod(map,q,lod).rgb; float l=max(c.r,max(c.g,c.b)), al=clamp(dd.g*look.x*mix(1.,smoothstep(.0,.05,l),THIN),.01,.96), k=pow(1.-al,w*steep);
        // Written so that one full skin adds exactly the photo's colour, however many steps it took.
        col+=T*c*(1.-k)/al; T*=k;
      }
    }
    // Loose gas: soft light spilled from the photo, broken into wisps, also past the photo's border.
    if(look.y>0.){
      vec3 e3=abs(p)/box; float rim=(1.-smoothstep(.4,1.,length(e3.xy)))*(1.-smoothstep(.6,1.,e3.z));
      float g=texture(cloud,p*vec3(.9,.9,1.1)+seed).r*.65+texture(cloud,p*2.7+seed*3.).r*.35; g=smoothstep(.42,.85,g);
      float m=g*rim*exp(-abs(z-d)*3.2)*dt*look.y;
      if(m>.0005){ vec3 h=textureLod(map,.5+(uv-.5)*min(1.,.34/max(.001,max(abs(uv.x-.5),abs(uv.y-.5)))),log2(texH)-3.6).rgb; col+=T*h*m*mix(1.,.12,dd.g*inside); T*=1.-m*.22; }
    }
    uP=u; fP=f; dP=d; qP=uv; has=inside>0.;
  }
  gl_FragColor=vec4(col*gain,1.-T);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}`

const lv = ['low', 'high', 'ultra'] as const
/** Small copy first, for the view from the solar system. The big one loads once you head there. */
function useDeepTexture(id: string, near: boolean) {
  const quality = useStore((s) => s.quality), [tex, setTex] = useState<[THREE.Texture, number]>([blank, 1])
  useEffect(() => {
    let live = true
    const want = !near ? 0 : quality === 'ultra' ? 2 : quality === 'high' ? 1 : 0
    void (async () => { for (const l of want === 2 ? [0, 1, 2] : want ? [0, 1] : [0]) { try { const t = await loadTexture(`deep/${lv[l]}/${id}`, null); if (live) setTex([t, (t.image as HTMLImageElement).height]) } catch { /* keep the smaller one */ } if (!live) return } })()
    return () => { live = false }
  }, [id, near, quality])
  return tex
}

/** Deep fields: every galaxy is its own card at its own depth, turned to face the camera, so it stays sharp from any side. */
const CARDS = {
  vert: `attribute vec4 rect; attribute float dep; uniform vec2 pic; uniform float E,Z; uniform vec3 eye; varying vec2 vU; varying float vD;
    void main(){ vec2 u=mix(rect.xy,rect.zw,position.xy+.5), m=(rect.xy+rect.zw)*.5; float z=(dep-.5)*Z, s=(E-z)/E; vec3 c=vec3((m-.5)*pic*s,z), f=normalize(eye-c), f0=normalize(vec3(0.,0.,E)-c);
      vec3 a=(vec3((u-.5)*pic*s,z)-c); vec3 ax=cross(f0,f); float k=dot(f0,f); a=a+cross(ax,a)+cross(ax,cross(ax,a))/max(1.+k,.02);
      vU=u; vD=dep; gl_Position=projectionMatrix*modelViewMatrix*vec4(c+a,1.); }`,
  frag: `uniform sampler2D map,dm; uniform float gain; varying vec2 vU; varying float vD; void main(){ vec4 d=texture2D(dm,vU); if(abs(d.r-vD)>.003) discard; vec3 c=texture2D(map,vU).rgb; gl_FragColor=vec4(c*gain,smoothstep(.0,.06,max(c.r,max(c.g,c.b)))*.85);
      #include <tonemapping_fragment>
      #include <colorspace_fragment>
    }`,
}
const c = new THREE.Vector3(), q = new THREE.Quaternion()
function Place({ d }: { d: D }) {
  const low = useStore((s) => s.quality) === 'low', ultra = useStore((s) => s.quality) === 'ultra', near = useStore((s) => s.target === d.id || s.nearest === d.id)
  const [map, texH] = useDeepTexture(d.id, near), [dm, setDm] = useState<THREE.Texture | null>(null), [stars, setStars] = useState<THREE.BufferGeometry | null>(null)
  const group = useRef<THREE.Group>(null!), turn = useMemo(() => deepTurn(d), [d]), E = eyeOf(d), Z = d.depth, field = d.kind === 'field'
  useEffect(() => { let live = true; loadTexture(`deep/${d.id}_d`, null, true).then((t) => { t.generateMipmaps = false; t.minFilter = t.magFilter = field ? THREE.NearestFilter : THREE.LinearFilter; t.needsUpdate = true; if (live) setDm(t) }).catch(() => {}); return () => { live = false } }, [d, field])
  const box = useMemo(() => { const k = field || d.kind === 'group' ? 1.02 + Z / 2 / E : ((d.kind === 'nebula' ? 1.6 : 1.3) * (E + Z / 2)) / E; return new THREE.Vector3((d.aspect / 2) * k, 0.5 * k, (Z / 2) * 1.12) }, [d, E, Z, field])
  const most = low ? 16 : ultra ? 48 : 30
  const mat = useMemo(() => new THREE.ShaderMaterial({
    side: field ? THREE.DoubleSide : THREE.BackSide, transparent: true, depthWrite: false, blending: THREE.CustomBlending, blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor,
    defines: { STEPS: most + 1, THIN: d.kind === 'nebula' ? '0.' : '1.' }, vertexShader: field ? CARDS.vert : VERT, fragmentShader: field ? CARDS.frag : FRAG,
    uniforms: { map: { value: blank }, dm: { value: blank }, cloud: { value: cloud }, eye: { value: new THREE.Vector3() }, box: { value: box }, pic: { value: new THREE.Vector2(d.aspect, 1) }, E: { value: E }, Z: { value: Z }, gain: { value: 0 }, px: { value: 0.001 }, texH: { value: 1 }, steps: { value: most }, seed: { value: d.ra * 0.013 }, look: { value: new THREE.Vector3(...LOOK[d.kind]) } },
  }), [d, E, Z, box, most, field])
  mat.uniforms.map.value = map; mat.uniforms.texH.value = texH; if (dm) mat.uniforms.dm.value = dm
  const [cards, setCards] = useState<THREE.InstancedBufferGeometry | null>(null)
  useEffect(() => {
    if (!field) return
    let live = true
    fetch(`/deep/${d.id}_q.bin`).then((r) => { if (!r.ok) throw r; return r.arrayBuffer() }).then((b) => {
      const v = new Uint16Array(b), n = v.length / 5, rect = new Float32Array(n * 4), dep = new Float32Array(n)
      for (let i = 0; i < n; i++) { for (let k = 0; k < 4; k++) rect[i * 4 + k] = v[i * 5 + k] / 65535; dep[i] = v[i * 5 + 4] / 255 }
      const g = new THREE.InstancedBufferGeometry(), p = new THREE.PlaneGeometry(1, 1); g.index = p.index; g.setAttribute('position', p.attributes.position); g.instanceCount = n
      g.setAttribute('rect', new THREE.InstancedBufferAttribute(rect, 4)); g.setAttribute('dep', new THREE.InstancedBufferAttribute(dep, 1)); if (live) setCards(g)
    }).catch(() => {})
    return () => { live = false }
  }, [d, field])
  // Stars cut out of the photo, each with its own colour and brightness, set at different depths in the gas.
  useEffect(() => {
    if (d.kind === 'group' || field || !near || stars) return
    let live = true
    fetch(`/deep/${d.id}.bin`).then((r) => { if (!r.ok) throw r; return r.arrayBuffer() }).then((b) => {
      const n = Math.floor(b.byteLength / 10), D = new DataView(b), pos = new Float32Array(n * 3), col = new Float32Array(n * 3), wide = new Float32Array(n)
      for (let i = 0; i < n; i++) {
        const z = (D.getUint8(i * 10 + 4) / 255 - 0.5) * Z, s = (E - z) / E
        pos.set([(D.getUint16(i * 10, true) / 65535 - 0.5) * d.aspect * s, (D.getUint16(i * 10 + 2, true) / 65535 - 0.5) * s, z], i * 3)
        const peak = (D.getUint8(i * 10 + 8) / 255) ** 2; for (let k = 0; k < 3; k++) col[i * 3 + k] = (D.getUint8(i * 10 + 5 + k) / 255) ** 2 * peak
        wide[i] = D.getUint8(i * 10 + 9) / 10 / d.px // measured width, in picture heights
      }
      const g = new THREE.BufferGeometry(); g.setAttribute('position', new THREE.BufferAttribute(pos, 3)); g.setAttribute('color', new THREE.BufferAttribute(col, 3)); g.setAttribute('wide', new THREE.BufferAttribute(wide, 1))
      g.setDrawRange(0, low ? 3500 : n); if (live) setStars(g) // brightest first
    }).catch(() => {})
    return () => { live = false }
  }, [d, low, near, E, Z, field, stars])
  const starMat = useMemo(() => new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, uniforms: { k: { value: 1 }, dpr: { value: 1 }, e: { value: 0 }, scale: { value: 1 } },
    vertexShader: `attribute float wide; attribute vec3 color; uniform float k,dpr,e,scale; varying vec3 c;
      void main(){ vec4 p=modelViewMatrix*vec4(position,1.); gl_Position=projectionMatrix*p; float real=8.5*wide*scale*k/max(-p.z,1e-6), size=clamp(real,2.6*dpr,90.*dpr);
        c=color*e*.85*min(1.,real*real/(size*size)); gl_PointSize=size; }`, // a star smaller than a pixel keeps its total light
    fragmentShader: `varying vec3 c; void main(){ vec2 q=gl_PointCoord*2.-1.; float r=length(q), g=(exp(-r*r*9.)+.1*exp(-r*r*3.))*smoothstep(1.,.75,r);
      gl_FragColor=vec4(c*g+vec3(g*g*.3)*dot(c,vec3(.333)),1.);
      #include <tonemapping_fragment>
      #include <colorspace_fragment>
    }`,
  }), [])
  useFrame(({ camera, gl, size }) => {
    const real = useStore.getState().scale === 'true', p = sim.bodies.get(d.id)!, h = deepHeight(d, real), G = group.current, cam = camera as THREE.PerspectiveCamera
    let k = project(p, G.position); const away = c.copy(G.position).sub(frame.cam).length(), reach = away + h * k * (box.length() + 0.1)
    if (reach > 40000) { const f = 40000 / reach; k *= f; G.position.sub(frame.cam).multiplyScalar(f).add(frame.cam) } // keep it inside the drawing range
    G.scale.setScalar(h * k)
    const u = mat.uniforms, eye = (u.eye.value as THREE.Vector3).copy(camera.position).sub(G.position).applyQuaternion(q.copy(turn).invert()).divideScalar(h * k), far = eye.length()
    const close = 1 - THREE.MathUtils.smoothstep(far, 2.2, 6)
    u.gain.value = (0.4 + 0.6 * expo.v) * (0.8 + 0.2 * close) * (dm && map !== blank ? 1 : 0); u.px.value = (2 * Math.tan((cam.fov * Math.PI) / 360)) / (size.height * gl.getPixelRatio()); if (near) expo.near = close; u.steps.value = far > 6 ? Math.min(most, low ? 9 : 14) : most
    starMat.uniforms.k.value = 1 / u.px.value; starMat.uniforms.scale.value = h * k; starMat.uniforms.dpr.value = gl.getPixelRatio(); starMat.uniforms.e.value = close * expo.v * (low ? 0.3 : 1) // Low blends after the colour curve, where added light looks stronger
  })
  return (
    <group ref={group} quaternion={turn}>
      {field ? cards && <mesh material={mat} geometry={cards} renderOrder={-6} frustumCulled={false} /> : <mesh material={mat} renderOrder={-6}><boxGeometry args={[box.x * 2, box.y * 2, box.z * 2]} /></mesh>}
      {near && stars && <points geometry={stars} material={starMat} renderOrder={-5} frustumCulled={false} />}
    </group>
  )
}

/** Fine dust that streams past the shuttle near a deep-space place, so speed and depth can be felt. */
function Dust() {
  const n = 1400, ref = useRef<THREE.Points>(null!), tint = useMemo(() => new THREE.Color(), [])
  const geo = useMemo(() => { const g = new THREE.BufferGeometry(), a = new Float32Array(n * 3); for (let i = 0; i < a.length; i++) a[i] = Math.random(); g.setAttribute('position', new THREE.BufferAttribute(a, 3)); return g }, [])
  const mat = useMemo(() => new THREE.ShaderMaterial({
    transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, uniforms: { off: { value: new THREE.Vector3() }, k: { value: 0 }, dpr: { value: 1 }, tint: { value: tint } },
    vertexShader: `uniform vec3 off; uniform float dpr,k; varying float a; void main(){ vec3 p=(fract(position-off)-.5)*90.; vec4 v=modelViewMatrix*vec4(p,1.); gl_Position=projectionMatrix*v; float r=length(p); a=k*smoothstep(45.,20.,r)*smoothstep(1.5,5.,-v.z)*(.25+.75*fract(position.x*91.7)); gl_PointSize=clamp(26./-v.z,1.1,3.)*dpr; }`,
    fragmentShader: `uniform vec3 tint; varying float a; void main(){ float r=length(gl_PointCoord-.5)*2.; gl_FragColor=vec4(tint*a*exp(-r*r*4.),1.);
      #include <tonemapping_fragment>
      #include <colorspace_fragment>
    }`,
  }), [tint])
  useFrame(({ gl }) => {
    const d = deepById.get(sim.nearest), u = mat.uniforms, on = d && d.kind !== 'field'
    ref.current.visible = !!on; if (!on) return
    const real = useStore.getState().scale === 'true', h = deepHeight(d, real)
    u.k.value = 0.55 * (1 - THREE.MathUtils.smoothstep(sim.pos.distanceTo(sim.bodies.get(d.id)!) / h, 1, 3)); tint.set(d.glow); u.dpr.value = gl.getPixelRatio()
    const s = (d.h / h) / 260; (u.off.value as THREE.Vector3).set((sim.pos.x * s) % 1, (sim.pos.y * s) % 1, (sim.pos.z * s) % 1)
  })
  return <points ref={ref} geometry={geo} material={mat} frustumCulled={false} renderOrder={-4} />
}

export function DeepSpace() {
  const dust = useStore((s) => s.quality) !== 'low'
  return <>{DEEP.map((d) => <Place key={d.id} d={d} />)}{dust && <Dust />}</>
}
