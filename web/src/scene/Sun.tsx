import { useMemo, useRef } from 'react'
import { useFrame } from '@react-three/fiber'
import * as THREE from 'three'
import { ALL } from '../bodies'
import { radius } from '../ephemeris'
import { project, sim } from '../sim'
import { useStore } from '../store'
import { NOISE } from './glsl'

const OUT = `
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }`
/** Sunspot groups: [longitude, latitude, size]. Real spots also sit in two bands either side of the equator, and are small. */
const SPOTS: [number, number, number][] = [
  [0.62, 0.28, 0.021], [0.665, 0.265, 0.015], [0.64, 0.30, 0.007], [0.69, 0.285, 0.006], [0.655, 0.245, 0.006], [-0.45, 0.2, 0.012], [-0.12, -0.1, 0.007], [-0.09, -0.11, 0.006], [-0.5, -0.24, 0.01],
  [2.1, -0.26, 0.018], [2.15, -0.25, 0.011], [2.12, -0.29, 0.006], [3.7, 0.2, 0.016], [3.74, 0.19, 0.012], [4.9, -0.3, 0.013], [4.94, -0.29, 0.008],
]

/** A magnetic loop of glowing gas, standing on the Sun's edge or face. */
function loop(lon: number, lat: number, size: number, tilt: number, seed: number) {
  const out = new THREE.Vector3(Math.cos(lat) * Math.cos(lon), Math.sin(lat), -Math.cos(lat) * Math.sin(lon))
  const along = new THREE.Vector3(0, 1, 0).cross(out).normalize().applyAxisAngle(out, tilt), side = new THREE.Vector3().crossVectors(out, along)
  const gs: THREE.TubeGeometry[] = []
  for (let k = 0; k < 14; k++) {
    const w = size * (0.75 + 0.5 * Math.abs(Math.sin(seed * 3 + k * 1.7))), h = size * (0.55 + 0.75 * Math.abs(Math.cos(seed + k * 2.3))), off = (k - 6.5) * size * 0.045
    const pts = Array.from({ length: 25 }, (_, i) => {
      const a = (i / 24) * Math.PI, wob = Math.sin(a * 3 + k + seed) * size * 0.05
      return out.clone().multiplyScalar(0.992 + Math.sin(a) * h).addScaledVector(along, Math.cos(a) * w * 0.8 + wob).addScaledVector(side, off + wob)
    })
    gs.push(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), 60, size * (0.014 + 0.03 * Math.abs(Math.sin(k * 5 + seed))), 7, false))
  }
  return gs
}

const dir = new THREE.Vector3(), at = new THREE.Vector3()
export function Sun() {
  const group = useRef<THREE.Group>(null!), corona = useRef<THREE.Mesh>(null!), glare = useRef<THREE.Mesh>(null!), ball = useRef<THREE.Group>(null!)
  const high = useStore((s) => s.quality) !== 'low'
  const surface = useMemo(() => new THREE.ShaderMaterial({
    uniforms: { t: { value: 0 }, white: { value: 0 }, spots: { value: SPOTS.map(([o, a, r]) => new THREE.Vector4(Math.cos(a) * Math.cos(o), Math.sin(a), -Math.cos(a) * Math.sin(o), r)) } },
    vertexShader: `varying vec3 vP; varying vec3 vN; varying vec3 vV;
      void main(){ vP=normalize(position); vec4 w=modelMatrix*vec4(position,1.); vN=normalize(mat3(modelMatrix)*normal); vV=normalize(cameraPosition-w.xyz); gl_Position=projectionMatrix*viewMatrix*w; }`,
    fragmentShader: `uniform float t,white; uniform vec4 spots[${SPOTS.length}]; varying vec3 vP; varying vec3 vN; varying vec3 vV; ${NOISE}
      vec3 h33(vec3 p){ return vec3(h3(p),h3(p+17.3),h3(p+41.7)); }
      // Distance to the nearest edge between boiling cells: bright granules, dark lanes.
      float cells(vec3 x,float s){ vec3 i=floor(x),f=fract(x); float a=9.,b=9.;
        for(int z=-1;z<=1;z++)for(int y=-1;y<=1;y++)for(int k=-1;k<=1;k++){ vec3 g=vec3(k,y,z),o=h33(i+g); o=.5+.38*sin(s+6.283*o); vec3 d=g+o-f; float q=dot(d,d); if(q<a){b=a;a=q;}else if(q<b)b=q; }
        return sqrt(b)-sqrt(a); }
      void main(){
        float mu=clamp(dot(normalize(vN),normalize(vV)),0.,1.), px=length(fwidth(vP));
        // Colour from centre to edge, sampled from NASA's SDO/HMI picture. The orange is NASA's added filter colour.
        float q=sqrt(1.-mu*mu); vec3 disc=mix(vec3(.948,.52,.070),vec3(.955,.41,.0097),smoothstep(0.,.55,q)); disc=mix(disc,vec3(.973,.31,.002),smoothstep(.45,.72,q)); disc=mix(disc,vec3(.982,.20,.0008),smoothstep(.68,.87,q)); disc=mix(disc,vec3(.95,.115,.0008),smoothstep(.84,.95,q)); disc=mix(disc,vec3(.42,.045,.001),smoothstep(.94,1.,q));
        
        vec3 warp=vec3(vn(vP*30.),vn(vP*30.+7.),vn(vP*30.+15.))*.02;
        float big=${high ? 'mix(.5,smoothstep(-.12,.85,cells((vP+warp)*95.,t*.55)),smoothstep(.010,.003,px))' : '.5'};
        float fine=${high ? 'mix(.5,smoothstep(-.12,.8,cells((vP+warp*.5)*300.,t*1.1)),smoothstep(.0033,.0009,px))' : 'fbm(vP*60.+t*.05)'};
        float gran=(1.+(big-.55)*.30+(fine-.55)*.42)*(.965+.07*fbm(vP*16.+vec3(0.,t*.012,0.)));
        float dark=1.,near=0.;
        for(int i=0;i<${SPOTS.length};i++){ vec3 d=vP-spots[i].xyz; float r=length(d)/spots[i].w; if(r<5.){
          float a=vn(d/spots[i].w*2.6+float(i))*.55+vn(d/spots[i].w*9.+float(i))*.2;
          float rr=r*(1.28-a*.8); float fil=.82+.36*vn(vec3(normalize(d+1e-5)*34.)+float(i));
          float s=mix(.10,mix(.56*fil,1.,smoothstep(.86,1.04,rr)),smoothstep(.36,.50,rr)); dark=min(dark,s); near=max(near,smoothstep(5.,1.2,r)); } }
        // Faculae: bright patches around active regions, easiest to see near the edge.
        float fac=smoothstep(.52,.74,fbm(vP*34.+3.))*near*(.05+.95*q*q);
        vec3 col=disc*gran*dark*(1.+fac*vec3(.05,.30,.5));
        // Close up we look through an orange filter, as NASA's picture does. From afar the Sun is its true, dazzling white.
        gl_FragColor=vec4(mix(col*vec3(1.05,.93,.8),vec3(2.2,2.1,1.95),white),1.);${OUT}`,
  }), [high])
  const arcs = useMemo(() => {
    const mat = new THREE.ShaderMaterial({
      uniforms: { t: { value: 0 } }, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide,
      vertexShader: `varying vec2 u; varying float edge,h,mu; void main(){ u=uv; vec4 w=modelMatrix*vec4(position,1.); vec3 v=normalize(cameraPosition-w.xyz); edge=abs(dot(normalize(mat3(modelMatrix)*normal),v)); h=length(position); mu=dot(normalize(mat3(modelMatrix)*position),v); gl_Position=projectionMatrix*viewMatrix*w; }`,
      fragmentShader: `uniform float t; varying vec2 u; varying float edge,h,mu; ${NOISE}
        void main(){ float n=fbm(vec3(u.x*13.-t*.12,u.y*3.,t*.06+h*9.)); float a=pow(edge,1.5)*smoothstep(.36,.7,n)*smoothstep(.3,.02,mu);
          gl_FragColor=vec4(mix(vec3(.8,.05,.01),vec3(1.,.20,.04),n)*a*.6,1.);${OUT}`,
    })
    const spec: [number, number, number, number, number][] = [[1.57, 0.5, 0.045, 1.2, 2], [1.5, -0.35, 0.06, -0.5, 3], [4.7, 0.2, 0.05, 0.2, 5], [4.65, -0.55, 0.07, 1.5, 6], [3.1, 0.62, 0.05, 0.6, 8], [0.1, -0.6, 0.05, 1.1, 10]]
    return { mat, geos: spec.flatMap((s) => loop(...s)) }
  }, [])
  const glow = useMemo(() => new THREE.ShaderMaterial({
    uniforms: { t: { value: 0 }, cover: { value: 0 } }, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    vertexShader: `varying vec2 p; void main(){ p=position.xy; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.); }`,
    fragmentShader: `uniform float t,cover; varying vec2 p; ${NOISE}
      void main(){
        float r=length(p)*4.; if(r>4.||r<.97) discard; vec2 d=p/max(length(p),1e-4); float x=r-1.;
        // Streamers belong to the equator and plumes to the poles, as in eclipse photographs.
        float s=fbm(vec3(d*2.1,t*.006)), f=fbm(vec3(d*11.,r*.22-t*.01)), eq=mix(.55,1.,pow(abs(d.x),1.5));
        // The corona is a million times fainter than the disc, so a camera only shows it when something covers the Sun.
        float ec=(exp(-x*4.)*.75+.075/(.22+x*x*1.7))*(.5+.9*s*f*2.)*eq, plain=exp(-x*16.)*.05+exp(-x*3.)*.005;
        gl_FragColor=vec4(mix(vec3(1.,.42,.12)*plain,vec3(1.,.96,.90)*ec,cover)*(1.-smoothstep(1.6,4.,r)),1.);${OUT}`,
  }), [])
  // From far away the Sun is only a small disc, so a soft camera glare of fixed size shows how bright it is.
  const flare = useMemo(() => new THREE.ShaderMaterial({
    uniforms: { k: { value: 1 }, tint: { value: new THREE.Color(1, 0.95, 0.88) }, wide: { value: 0 } }, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    vertexShader: `varying vec2 p; void main(){ p=position.xy; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.); }`,
    fragmentShader: `uniform float k,wide; uniform vec3 tint; varying vec2 p; void main(){ float r=length(p); if(r>1.) discard; float a=atan(p.y,p.x);
        float ray=pow(abs(cos(a*4.+.4)),90.)*exp(-r*11.)*.22; float g=(exp(-r*mix(38.,20.,wide))*mix(2.6,9.,wide)+exp(-r*mix(17.,9.,wide))*mix(.16,1.5,wide)+.004/(r*r*9.+.03)+ray)*(1.-smoothstep(.4,1.,r));
        gl_FragColor=vec4(mix(tint,vec3(1.),exp(-r*mix(30.,13.,wide)))*g*k,1.);${OUT}`,
  }), [])
  useFrame(({ camera, clock }) => {
    const k = project(sim.bodies.get('sun')!, group.current.position) * radius('sun', useStore.getState().scale === 'true')
    group.current.scale.setScalar(k); ball.current.quaternion.copy(sim.sky.rot.get('sun')!)
    surface.uniforms.t.value = glow.uniforms.t.value = arcs.mat.uniforms.t.value = clock.elapsedTime
    corona.current.quaternion.copy(camera.quaternion); glare.current.quaternion.copy(camera.quaternion)
    const d = group.current.position.distanceTo(camera.position), size = k / d // apparent radius
    glare.current.scale.setScalar((d * 0.42) / k); 
    // How much of the Sun is hidden, and whether its light is coming through Earth's air.
    let cover = 0, air = 0; const S = dir.copy(group.current.position).sub(camera.position).divideScalar(d), real = useStore.getState().scale === 'true'
    for (const b of ALL) {
      const kk = project(sim.bodies.get(b.id)!, at), R = kk * radius(b.id, real); at.sub(camera.position); const along = at.dot(S); if (along <= 0 || along > d) continue
      const miss = Math.sqrt(Math.max(0, at.lengthSq() - along * along)), sun = (k / d) * along, c = 1 - THREE.MathUtils.smoothstep(miss, Math.max(R - sun, 0), R + sun * 0.2)
      cover = Math.max(cover, c * Math.min(1, R / sun)); if (b.id === 'earth') air = 1 - THREE.MathUtils.smoothstep(miss / R, 1.004, 1.03)
    }
    glow.uniforms.cover.value += (THREE.MathUtils.smoothstep(cover, 0.75, 1) - glow.uniforms.cover.value) * 0.12
    surface.uniforms.white.value = 1 - THREE.MathUtils.smoothstep(size, 0.05, 0.16)
    const f = flare.uniforms; f.k.value = (1 - THREE.MathUtils.smoothstep(size, 0.03, 0.16)) * (1 - cover); f.wide.value = air; f.tint.value.setRGB(1, 0.95 - air * 0.5, 0.88 - air * 0.74)
  })
  return (
    <group ref={group}>
      <group ref={ball}>
        <mesh material={surface}><sphereGeometry args={[1, 128, 64]} /></mesh>
        {arcs.geos.map((g, i) => <mesh key={i} geometry={g} material={arcs.mat} renderOrder={4} />)}
      </group>
      <mesh ref={corona} material={glow} scale={4} renderOrder={2}><planeGeometry args={[2, 2]} /></mesh>
      <mesh ref={glare} material={flare} renderOrder={5}><planeGeometry args={[2, 2]} /></mesh>
    </group>
  )
}
