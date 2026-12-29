import { useMemo, useRef } from 'react'
import { useFrame } from '@react-three/fiber'
import * as THREE from 'three'
import { radius } from '../ephemeris'
import { project, sim } from '../sim'
import { useStore } from '../store'
import { NOISE } from './glsl'

const OUT = `
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }`
/** Sunspot groups: [longitude, latitude, size]. Real spots also sit in two bands either side of the equator. */
const SPOTS: [number, number, number][] = [
  [0.3, 0.3, 0.062], [0.43, 0.27, 0.04], [0.36, 0.34, 0.018], [0.5, 0.32, 0.016], [2.1, -0.26, 0.05], [2.22, -0.23, 0.028], [2.16, -0.31, 0.014],
  [3.7, 0.2, 0.045], [3.81, 0.17, 0.034], [4.9, -0.38, 0.036], [5.0, -0.35, 0.02], [5.6, 0.4, 0.03], [1.2, 0.14, 0.022], [3.1, -0.16, 0.03],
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

export function Sun() {
  const group = useRef<THREE.Group>(null!), corona = useRef<THREE.Mesh>(null!), glare = useRef<THREE.Mesh>(null!), ball = useRef<THREE.Group>(null!)
  const high = useStore((s) => s.quality) !== 'low'
  const surface = useMemo(() => new THREE.ShaderMaterial({
    uniforms: { t: { value: 0 }, spots: { value: SPOTS.map(([o, a, r]) => new THREE.Vector4(Math.cos(a) * Math.cos(o), Math.sin(a), -Math.cos(a) * Math.sin(o), r)) } },
    vertexShader: `varying vec3 vP; varying vec3 vN; varying vec3 vV;
      void main(){ vP=normalize(position); vec4 w=modelMatrix*vec4(position,1.); vN=normalize(mat3(modelMatrix)*normal); vV=normalize(cameraPosition-w.xyz); gl_Position=projectionMatrix*viewMatrix*w; }`,
    fragmentShader: `uniform float t; uniform vec4 spots[${SPOTS.length}]; varying vec3 vP; varying vec3 vN; varying vec3 vV; ${NOISE}
      vec3 h33(vec3 p){ return vec3(h3(p),h3(p+17.3),h3(p+41.7)); }
      // Distance to the nearest edge between boiling cells: bright granules, dark lanes.
      float cells(vec3 x,float s){ vec3 i=floor(x),f=fract(x); float a=9.,b=9.;
        for(int z=-1;z<=1;z++)for(int y=-1;y<=1;y++)for(int k=-1;k<=1;k++){ vec3 g=vec3(k,y,z),o=h33(i+g); o=.5+.38*sin(s+6.283*o); vec3 d=g+o-f; float q=dot(d,d); if(q<a){b=a;a=q;}else if(q<b)b=q; }
        return sqrt(b)-sqrt(a); }
      void main(){
        float mu=clamp(dot(normalize(vN),normalize(vV)),0.,1.), px=length(fwidth(vP));
        // Limb darkening measured for visible light: the edge is dimmer and redder.
        vec3 limb=vec3(1.)-vec3(.42,.62,.82)*(1.-mu)-vec3(.14,.20,.17)*(1.-mu)*(1.-mu);
        vec3 warp=vec3(vn(vP*30.),vn(vP*30.+7.),vn(vP*30.+15.))*.02;
        float big=${high ? 'mix(.5,smoothstep(-.12,.85,cells((vP+warp)*95.,t*.55)),smoothstep(.010,.003,px))' : '.5'};
        float fine=${high ? 'mix(.5,smoothstep(-.12,.8,cells((vP+warp*.5)*300.,t*1.1)),smoothstep(.0033,.0009,px))' : 'fbm(vP*60.+t*.05)'};
        float mottled=fbm(vP*7.+vec3(0.,t*.012,0.)), gran=mix(.58,1.22,big)*mix(.72,1.18,fine)*(.42+1.1*mottled);
        float dark=1.,near=0.;
        for(int i=0;i<${SPOTS.length};i++){ vec3 d=vP-spots[i].xyz; float r=length(d)/spots[i].w; if(r<4.){
          float a=vn(d/spots[i].w*2.6+float(i))*.55+vn(d/spots[i].w*9.+float(i))*.2;
          float rr=r*(1.28-a*.8); float fil=.82+.36*vn(vec3(normalize(d+1e-5)*34.)+float(i));
          float s=mix(.10,mix(.56*fil,1.,smoothstep(.86,1.04,rr)),smoothstep(.36,.50,rr)); dark=min(dark,s); near=max(near,smoothstep(4.,1.2,r)); } }
        // Faculae: bright patches around active regions, easiest to see near the edge.
        float fac=smoothstep(.54,.78,fbm(vP*19.+3.))*near*(.25+.75*(1.-mu));
        vec3 col=vec3(1.,.47,.115)*limb*gran*dark*(1.+fac*.45);
        col=mix(col,col*vec3(1.,.72,.45),(1.-dark)*.5);
        // A thin red chromosphere line at the very edge.
        col+=vec3(1.,.16,.04)*smoothstep(.13,.0,mu)*.4;
        gl_FragColor=vec4(col*1.42,1.);${OUT}`,
  }), [high])
  const arcs = useMemo(() => {
    const mat = new THREE.ShaderMaterial({
      uniforms: { t: { value: 0 } }, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending, side: THREE.DoubleSide,
      vertexShader: `varying vec2 u; varying float edge,h,mu; void main(){ u=uv; vec4 w=modelMatrix*vec4(position,1.); vec3 v=normalize(cameraPosition-w.xyz); edge=abs(dot(normalize(mat3(modelMatrix)*normal),v)); h=length(position); mu=dot(normalize(mat3(modelMatrix)*position),v); gl_Position=projectionMatrix*viewMatrix*w; }`,
      fragmentShader: `uniform float t; varying vec2 u; varying float edge,h,mu; ${NOISE}
        void main(){ float n=fbm(vec3(u.x*13.-t*.12,u.y*3.,t*.06+h*9.)); float a=pow(edge,1.5)*smoothstep(.36,.7,n)*smoothstep(.75,.1,mu);
          gl_FragColor=vec4(mix(vec3(1.,.10,.02),vec3(1.,.34,.10),n)*a*.7,1.);${OUT}`,
    })
    const spec: [number, number, number, number, number][] = [[0.36, 0.3, 0.13, 0.4, 1], [1.3, 0.55, 0.09, 1.2, 2], [2.15, -0.26, 0.15, -0.5, 3], [2.9, 0.75, 0.07, 0.8, 4], [3.75, 0.2, 0.12, 0.2, 5], [4.5, -0.65, 0.1, 1.5, 6], [5.0, -0.36, 0.14, -0.9, 7], [5.7, 0.4, 0.1, 0.6, 8], [0.9, -0.5, 0.08, 0.1, 9], [4.2, 0.5, 0.07, 1.1, 10]]
    return { mat, geos: spec.flatMap((s) => loop(...s)) }
  }, [])
  const glow = useMemo(() => new THREE.ShaderMaterial({
    uniforms: { t: { value: 0 } }, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    vertexShader: `varying vec2 p; void main(){ p=position.xy; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.); }`,
    fragmentShader: `uniform float t; varying vec2 p; ${NOISE}
      void main(){
        float r=length(p)*4.; if(r>4.||r<.97) discard; vec2 d=p/max(length(p),1e-4); float x=r-1.;
        // Streamers belong to the equator and plumes to the poles, as in eclipse photographs.
        float s=fbm(vec3(d*2.1,t*.006)), f=fbm(vec3(d*11.,r*.22-t*.01)), eq=mix(.55,1.,pow(abs(d.x),1.5));
        float a=exp(-x*9.)*.34+exp(-x*2.6)*.10*(.35+1.3*s*f*2.)*eq+.012/(1.+x*x*3.);
        gl_FragColor=vec4(mix(vec3(1.,.70,.42),vec3(1.,.52,.26),exp(-x*12.))*a*(1.-smoothstep(2.6,4.,r)),1.);${OUT}`,
  }), [])
  // From far away the Sun is only a small disc, so a soft camera glare of fixed size shows how bright it is.
  const flare = useMemo(() => new THREE.ShaderMaterial({
    uniforms: { k: { value: 1 } }, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    vertexShader: `varying vec2 p; void main(){ p=position.xy; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.); }`,
    fragmentShader: `uniform float k; varying vec2 p; void main(){ float r=length(p); if(r>1.) discard; float a=atan(p.y,p.x);
        float ray=pow(abs(cos(a*3.+.4)),60.)*exp(-r*7.)*.35; float g=(exp(-r*46.)*1.6+.010/(r*r*9.+.03)+ray)*(1.-smoothstep(.4,1.,r));
        gl_FragColor=vec4(vec3(1.,.93,.82)*g*k,1.);${OUT}`,
  }), [])
  useFrame(({ camera, clock }) => {
    const k = project(sim.bodies.get('sun')!, group.current.position) * radius('sun', useStore.getState().scale === 'true')
    group.current.scale.setScalar(k); ball.current.quaternion.copy(sim.sky.rot.get('sun')!)
    surface.uniforms.t.value = glow.uniforms.t.value = arcs.mat.uniforms.t.value = clock.elapsedTime
    corona.current.quaternion.copy(camera.quaternion); glare.current.quaternion.copy(camera.quaternion)
    const d = group.current.position.distanceTo(camera.position), size = k / d // apparent radius
    glare.current.scale.setScalar((d * 0.42) / k); flare.uniforms.k.value = 1 - THREE.MathUtils.smoothstep(size, 0.03, 0.16)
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
