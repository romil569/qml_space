import { useMemo, useRef, useState } from 'react'
import { useFrame } from '@react-three/fiber'
import * as THREE from 'three'
import type { Body } from '../bodies'
import { sim } from '../sim'
import { useStore } from '../store'
import { useTexture } from './textures'
import { Rings, RING } from './Rings'

const VERT = `varying vec2 vUv; varying vec3 vW; varying vec3 vN; varying vec3 vT;
void main(){ vUv=uv; vec4 w=modelMatrix*vec4(position,1.); vW=w.xyz; mat3 m=mat3(modelMatrix);
  vN=normalize(m*normal); vT=normalize(m*vec3(normal.z+1e-5,0.,-normal.x)); gl_Position=projectionMatrix*viewMatrix*w; }`

const FRAG = `uniform sampler2D map,night,clouds,nrm,spec,ring; uniform float t,bump,airK,gain; uniform vec3 air,center,axis; uniform vec2 ringR; uniform vec2 texel;
varying vec2 vUv; varying vec3 vW; varying vec3 vN; varying vec3 vT;
float lum(vec2 u){ return dot(texture2D(map,u).rgb,vec3(.33)); }
void main(){
  vec3 N=normalize(vN),T=normalize(vT),B=cross(N,T),V=normalize(cameraPosition-vW),S=normalize(-vW);
  float flat_=dot(N,S); vec3 n=N;
  vec3 col=texture2D(map,vUv).rgb; col=mix(vec3(dot(col,vec3(.4,.5,.1))),col,min(1.,gain*1.6))*gain;
  #ifdef EARTH
    vec3 m=texture2D(nrm,vUv).xyz*2.-1.; n=normalize(N+(T*m.x+B*m.y)*1.1);
  #else
    if(bump>0.){ float h=lum(vUv); n=normalize(N-(T*(lum(vUv+vec2(texel.x,0.))-h)+B*(lum(vUv+vec2(0.,texel.y))-h))*bump*1.5); }
  #endif
  float ndl=max(dot(n,S),0.)*smoothstep(-.02,.1,flat_);
  float shade=1.;
  #ifdef RINGS
    float d=dot(center-vW,axis)/dot(S,axis);
    if(d>0.){ float r=length(vW+S*d-center); float u=(r-ringR.x)/(ringR.y-ringR.x); if(u>0.&&u<1.) shade=1.-.8*texture2D(ring,vec2(u,.5)).a; }
  #endif
  vec3 lit;
  #ifdef EARTH
    vec2 cu=vUv+vec2(t*.0006,0.);
    float c=smoothstep(.08,.95,texture2D(clouds,cu).r);
    float cs=texture2D(clouds,cu+vec2(dot(S,T),dot(S,B))*.0035).r;
    float sea=texture2D(spec,vUv).r;
    col=mix(col,col*vec3(.75,.88,1.12),sea*.6);
    lit=col*ndl*(1.-.55*cs)*1.9;
    vec3 H=normalize(S+V); lit+=vec3(1.,.9,.74)*pow(max(dot(N,H),0.),90.)*sea*(1.-c)*smoothstep(0.,.2,flat_)*1.1;
    vec3 warm=mix(vec3(1.,.55,.32),vec3(1.),smoothstep(0.,.32,flat_));
    lit=mix(lit,vec3(1.75)*warm*max(flat_,0.)*smoothstep(-.02,.1,flat_),c*.93);
    float dark=1.-smoothstep(-.16,.06,flat_);
    vec3 city=texture2D(night,vUv).rgb; lit+=pow(city,vec3(1.45))*vec3(1.,.78,.48)*dark*(1.-c*.75)*3.2+col*dark*.006;
  #else
    lit=col*ndl*1.9*shade+col*.004;
  #endif
  float rim=1.-max(dot(N,V),0.);
  lit+=air*airK*(pow(rim,3.2)*.9+.05)*smoothstep(-.12,.45,flat_)*shade;
  gl_FragColor=vec4(lit,1.);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}`

const AIR_FRAG = `uniform vec3 center,air; uniform float R,RA,airK; varying vec3 vW;
void main(){
  vec3 d=normalize(vW-cameraPosition); vec3 o=center-cameraPosition; float along=max(dot(o,d),0.);
  vec3 p=cameraPosition+d*along-center; float h=(length(p)-R)/(RA-R);
  if(h>1.) discard;
  float day=smoothstep(-.28,.35,dot(normalize(p),normalize(-center)));
  float dens=exp(-max(h,0.)*4.2)*(1.-smoothstep(.75,1.,h));
  float fwd=pow(max(dot(d,normalize(-cameraPosition)),0.),24.);
  vec3 c=mix(vec3(1.,.42,.2),air,smoothstep(.05,.55,day));
  gl_FragColor=vec4(c*dens*airK*(day*1.15+fwd*.9*smoothstep(-.6,.1,dot(normalize(p),normalize(-center)))),1.);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}`

export function Planet({ body }: { body: Body }) {
  const quality = useStore((s) => s.quality)
  const [near, setNear] = useState(body.id === 'earth' || body.id === 'moon')
  const group = useRef<THREE.Group>(null!), globe = useRef<THREE.Mesh>(null!), tiltRef = useRef<THREE.Group>(null!)
  const earth = body.id === 'earth'
  const map = useTexture(body.tex, near)
  const night = useTexture(earth ? 'earth_night' : undefined), clouds = useTexture(earth ? 'earth_clouds' : undefined, true, true)
  const nrm = useTexture(earth ? 'earth_normal' : undefined, true, true), spec = useTexture(earth ? 'earth_spec' : undefined, true, true)
  const ring = useTexture(body.rings === 'saturn' ? 'saturn_ring' : undefined)
  const center = useMemo(() => new THREE.Vector3(), [])
  const mats = useMemo(() => {
    const air = new THREE.Color(body.atmosphere?.[0] ?? '#000')
    const RA = body.radius * (1 + ((body.atmosphere?.[1] ?? 1.01) - 1) * 1.5)
    const surface = new THREE.ShaderMaterial({
      vertexShader: VERT, fragmentShader: FRAG, defines: { ...(earth && { EARTH: 1 }), ...(body.rings === 'saturn' && { RINGS: 1 }) },
      uniforms: {
        map: { value: null }, night: { value: null }, clouds: { value: null }, nrm: { value: null }, spec: { value: null }, ring: { value: null },
        t: { value: 0 }, bump: { value: body.bump ?? 0 }, gain: { value: body.gain ?? 1 }, air: { value: air }, airK: { value: body.atmosphere ? body.atmosphere[2] * 0.6 : 0 },
        center: { value: center }, axis: { value: new THREE.Vector3(0, 1, 0) }, ringR: { value: new THREE.Vector2(...RING.saturn).multiplyScalar(body.radius) },
        texel: { value: new THREE.Vector2(1 / 1024, 1 / 512) },
      },
    })
    const halo = body.atmosphere && new THREE.ShaderMaterial({
      vertexShader: `varying vec3 vW; void main(){ vec4 w=modelMatrix*vec4(position,1.); vW=w.xyz; gl_Position=projectionMatrix*viewMatrix*w; }`,
      fragmentShader: AIR_FRAG, side: THREE.BackSide, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
      uniforms: { center: { value: center }, air: { value: air }, R: { value: body.radius }, RA: { value: RA }, airK: { value: body.atmosphere[2] } },
    })
    return { surface, halo, RA }
  }, [body, center, earth])
  Object.entries({ map, night, clouds, nrm, spec, ring }).forEach(([k, v]) => { mats.surface.uniforms[k].value = v })
  const img = map.image as { width: number; height: number } | null
  if (img && img.width > 1) mats.surface.uniforms.texel.value.set(1.5 / img.width, 1.5 / img.height)

  useFrame(({ camera }, dt) => {
    const p = sim.bodies.get(body.id)!
    group.current.position.copy(p); center.copy(p)
    globe.current.rotation.y += body.spin * dt
    mats.surface.uniforms.t.value = sim.time
    mats.surface.uniforms.axis.value.set(0, 1, 0).applyQuaternion(tiltRef.current.quaternion)
    const close = camera.position.distanceTo(p) < body.radius * 14
    if (close && !near) setNear(true)
  })
  const seg = quality === 'high' ? (body.parent ? 64 : 128) : body.parent ? 24 : 56
  return (
    <group ref={group}>
      <group ref={tiltRef} rotation={[0, 0, -THREE.MathUtils.degToRad(body.tilt)]}>
        <mesh ref={globe} material={mats.surface} rotation={[0, earth ? 3.6 : 1, 0]}><sphereGeometry args={[body.radius, seg, seg / 2]} /></mesh>
        {body.rings && <Rings body={body} center={center} />}
      </group>
      {mats.halo && <mesh material={mats.halo} renderOrder={3}><sphereGeometry args={[mats.RA, 64, 32]} /></mesh>}
    </group>
  )
}
