import { useMemo, useRef, useState } from 'react'
import { useFrame } from '@react-three/fiber'
import * as THREE from 'three'
import type { Body } from '../bodies'
import { radius } from '../ephemeris'
import { project, sim } from '../sim'
import { NOISE } from './glsl'
import { useStore } from '../store'
import { useTexture } from './textures'
import { Rings, RING } from './Rings'

const VERT = `uniform float flat_; varying vec2 vUv; varying vec3 vW; varying vec3 vN; varying vec3 vT;
void main(){ vUv=uv; vec4 w=modelMatrix*vec4(position,1.); vW=w.xyz; mat3 m=mat3(modelMatrix);
  vN=normalize(m*vec3(position.x,position.y/(flat_*flat_),position.z)); vT=normalize(m*vec3(position.z+1e-5,0.,-position.x)); gl_Position=projectionMatrix*viewMatrix*w; }`

const FRAG = `uniform sampler2D map,night,clouds,nrm,spec,ring; uniform float t,bump,airK,gain,R,flat_; uniform vec3 air,center,axis,S; uniform vec2 ringR; uniform vec2 texel;
varying vec2 vUv; varying vec3 vW; varying vec3 vN; varying vec3 vT; ${NOISE}
float lum(vec2 u){ return dot(texture2D(map,u).rgb,vec3(.33)); }
void main(){
  vec3 N=normalize(vN),T=normalize(vT),B=cross(N,T),V=normalize(cameraPosition-vW);
  float mu0=dot(N,S); vec3 n=N;
  vec3 col=texture2D(map,vUv).rgb; col=mix(vec3(dot(col,vec3(.4,.5,.1))),col,min(1.,gain*1.6))*gain;
  #ifdef EARTH
    vec3 m=texture2D(nrm,vUv).xyz*2.-1.; n=normalize(N+(T*m.x+B*m.y)*1.9);
  #else
    if(bump>0.){ float h=lum(vUv); n=normalize(N-(T*(lum(vUv+vec2(texel.x,0.))-h)+B*(lum(vUv+vec2(0.,texel.y))-h))*bump*1.5); }
  #endif
  float ndl=max(dot(n,S),0.)*smoothstep(-.01,.06,mu0);
  float shade=1.;
  #ifdef RINGS
    vec3 q=(vW-center)/R; float d=-dot(q,axis)/dot(S,axis);
    if(d>0.){ float r=length(q+S*d); float u=(r-ringR.x)/(ringR.y-ringR.x); if(u>0.&&u<1.) shade=1.-.92*texture2D(ring,vec2(u,.5)).a; }
  #endif
  vec3 lit; float rim=1.-max(dot(N,V),0.);
  #ifdef EARTH
    vec2 cu=vUv+vec2(t*.00002,0.);
    float raw=texture2D(clouds,cu).r, zoom=smoothstep(.0009,.00012,length(fwidth(vUv)));
    // Up close the cloud photo runs out of detail, so break its edges up with finer wisps.
    if(zoom>0.){ vec3 cp=vec3(cu*vec2(2.,1.),0.); float w=fbm(cp*900.)*.6+fbm(cp*3400.+4.)*.4-.47; raw+=w*zoom*1.1*smoothstep(.03,.3,raw)*(1.-.55*smoothstep(.6,1.,raw)); }
    float c=smoothstep(.1,.95,raw);
    // Clouds sit above the ground, so their shadows fall away from the Sun and stretch near sunset.
    vec2 off=vec2(dot(S,T)/max(.25,cos((vUv.y-.5)*3.1416)),dot(S,B)*2.)*.0011/max(mu0,.22);
    float cs=(smoothstep(.1,.95,texture2D(clouds,cu+off).r)*2.+smoothstep(.1,.95,texture2D(clouds,cu+off*1.7).r))/3.;
    float sea=texture2D(spec,vUv).r;
    col=mix(col*1.04,vec3(.004,.016,.036)+col*vec3(.18,.26,.32),sea*.92);
    float land=1.-sea; col=mix(col,mix(vec3(dot(col,vec3(.3,.55,.15))),col,.68)*vec3(1.02,.97,.98),land);
    if(zoom>0.) col*=1.+land*zoom*.7*(fbm(vec3(vUv*vec2(9000.,4500.),1.))-.47);
    lit=col*ndl*(1.-.72*cs*(1.-c))*1.75;
    // Sun glint: a tight mirror highlight broken up by waves, plus a faint wide sheen.
    vec3 w=vec3(vn(vW*0.+vec3(vUv*vec2(5200.,2600.),t*.2)),vn(vec3(vUv*vec2(2600.,1300.),t*.15+9.)),0.)-.5;
    vec3 H=normalize(S+V),Nw=normalize(N+(T*w.x+B*w.y)*.05); float hn=max(dot(Nw,H),0.), fr=.03+.6*pow(1.-max(dot(V,H),0.),5.);
    lit+=vec3(1.,.93,.8)*(pow(hn,900.)*7.+pow(hn,110.)*.9)*fr*3.4*sea*(1.-c)*(1.-.6*cs)*smoothstep(0.,.12,mu0);
    vec3 warm=mix(vec3(1.,.5,.27),vec3(1.),smoothstep(0.,.26,mu0));
    float relief=1.-.38*clamp(texture2D(clouds,cu+off*.6).r-texture2D(clouds,cu).r,-.6,1.);
    lit=mix(lit,vec3(1.45)*relief*warm*max(mu0,0.)*smoothstep(-.02,.06,mu0),c*.94);
    float dark=1.-smoothstep(-.14,-.015,mu0);
    vec3 city=texture2D(night,vUv).rgb; lit+=pow(city,vec3(1.6))*vec3(1.,.74,.42)*dark*(1.-c*.8)*2.6+col*dark*.003;
    // Rayleigh haze: thin overhead, bluer toward the edge, warm along the day-night line.
    float path=.035+.8*pow(rim,4.); vec3 haze=mix(vec3(1.,.45,.2),vec3(.30,.54,.95),smoothstep(-.02,.24,mu0));
    lit=lit*(1.-path*.55*smoothstep(-.05,.2,mu0))+haze*path*.95*smoothstep(-.09,.3,mu0);
  #else
    lit=col*ndl*1.8*shade+col*.0025;
    lit+=air*airK*(pow(rim,4.)*.7+.03)*smoothstep(-.08,.35,mu0)*shade;
    if(airK>0.) lit*=mix(1.,.62,pow(rim,3.)*step(.3,flat_)*float(flat_<.995));
  #endif
  gl_FragColor=vec4(lit,1.);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}`

const AIR_FRAG = `uniform vec3 center,air,S; uniform float R,thick,airK; varying vec3 vW;
void main(){
  vec3 d=normalize(vW-cameraPosition); vec3 o=center-cameraPosition; float along=max(dot(o,d),0.);
  vec3 p=cameraPosition+d*along-center; float h=(length(p)/R-1.)/thick;
  if(h>1.) discard;
  float mu=dot(normalize(p),S), day=smoothstep(-.2,.3,mu);
  float dens=exp(-max(h,0.)*5.)*(1.-smoothstep(.7,1.,h));
  float fwd=pow(max(dot(d,S),0.),16.)*smoothstep(-.5,.05,mu);
  // Lowest air is pale, higher air is deeper blue, and the edge near sunset is orange.
  vec3 c=mix(vec3(1.,.4,.15),mix(vec3(.75,.88,1.)*dot(air,vec3(.4)),air,smoothstep(0.,.4,h)),smoothstep(.02,.4,mu+.08));
  gl_FragColor=vec4(c*dens*airK*(day*.95+fwd*1.2),1.);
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
    const air = new THREE.Color(body.atmosphere?.[0] ?? '#000'), thick = (body.atmosphere?.[1] ?? 1.01) - 1, S = new THREE.Vector3(1, 0, 0), flat = 1 - (body.flat ?? 0)
    const surface = new THREE.ShaderMaterial({
      vertexShader: VERT, fragmentShader: FRAG, defines: { ...(earth && { EARTH: 1 }), ...(body.rings === 'saturn' && { RINGS: 1 }) },
      uniforms: {
        map: { value: null }, night: { value: null }, clouds: { value: null }, nrm: { value: null }, spec: { value: null }, ring: { value: null },
        t: { value: 0 }, bump: { value: body.bump ?? 0 }, gain: { value: body.gain ?? 1 }, air: { value: air }, airK: { value: body.atmosphere ? body.atmosphere[2] * 0.6 : 0 },
        center: { value: center }, axis: { value: new THREE.Vector3(0, 1, 0) }, ringR: { value: new THREE.Vector2(...RING.saturn) }, S: { value: S }, R: { value: 1 }, flat_: { value: flat },
        texel: { value: new THREE.Vector2(1 / 1024, 1 / 512) },
      },
    })
    // Fast-spinning giants are visibly flattened, so only the rounder planets get a separate halo.
    const halo = body.atmosphere && flat > 0.99 ? new THREE.ShaderMaterial({
      vertexShader: `varying vec3 vW; void main(){ vec4 w=modelMatrix*vec4(position,1.); vW=w.xyz; gl_Position=projectionMatrix*viewMatrix*w; }`,
      fragmentShader: AIR_FRAG, side: THREE.BackSide, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
      uniforms: { center: { value: center }, air: { value: air }, S: { value: S }, R: { value: 1 }, thick: { value: thick }, airK: { value: body.atmosphere[2] } },
    }) : null
    return { surface, halo, thick, S, flat }
  }, [body, center, earth])
  Object.entries({ map, night, clouds, nrm, spec, ring }).forEach(([k, v]) => { mats.surface.uniforms[k].value = v })
  const img = map.image as { width: number; height: number } | null
  if (img && img.width > 1) mats.surface.uniforms.texel.value.set(1.5 / img.width, 1.5 / img.height)

  useFrame(({ camera }) => {
    const p = sim.bodies.get(body.id)!, R = radius(body.id, useStore.getState().scale === 'true'), k = project(p, center) * R
    group.current.position.copy(center); group.current.scale.setScalar(k)
    globe.current.quaternion.copy(sim.sky.rot.get(body.id)!); tiltRef.current.quaternion.copy(globe.current.quaternion)
    mats.S.copy(p).negate().normalize()
    const u = mats.surface.uniforms
    u.t.value = (sim.ms / 60000) % 1e5; u.R.value = k; u.axis.value.set(0, 1, 0).applyQuaternion(globe.current.quaternion)
    if (mats.halo) mats.halo.uniforms.R.value = k
    if (!near && camera.position.distanceTo(center) < k * 14) setNear(true)
  })
  const seg = quality !== 'low' ? (body.parent ? 64 : earth ? 256 : 128) : body.parent ? 24 : earth ? 96 : 56
  return (
    <group ref={group}>
      <mesh ref={globe} material={mats.surface} scale={[1, mats.flat, 1]}><sphereGeometry args={[1, seg, seg / 2]} /></mesh>
      <group ref={tiltRef}>{body.rings && <Rings body={body} center={center} S={mats.S} />}</group>
      {mats.halo && <mesh material={mats.halo} renderOrder={3} scale={1 + mats.thick * 1.05}><sphereGeometry args={[1, 192, 96]} /></mesh>}
    </group>
  )
}
