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

const FRAG = `uniform sampler2D map,night,clouds,nrm,spec,ring,high; uniform float t,bump,airK,gain,R,flat_; uniform vec3 air,center,axis,S; uniform vec2 ringR; uniform vec2 texel;
varying vec2 vUv; varying vec3 vW; varying vec3 vN; varying vec3 vT; ${NOISE}
#ifdef RELIEF
/** Walks from the ground toward the Sun over NASA's measured heights, so peaks and crater rims throw true shadows. */
float sunlit(vec2 uv,vec3 L){
  float c=max(.06,cos((uv.y-.5)*3.14159)), h0=texture2D(high,uv).r*20.2-9.2, len=max(length(L.xy),1e-4), tanE=L.z/len, s=.0011, open=1.; vec2 dir=vec2(L.x/len/c/6.28319,L.y/len/3.14159);
  h0=h0/1737.4+.00006;
  for(int i=0;i<RELIEF;i++){ float t=(texture2D(high,uv+dir*s).r*20.2-9.2)/1737.4, ray=h0+s*tanE+s*s*.5; open=min(open,1.-smoothstep(-.0045*s,.0045*s,t-ray)); s*=STEP; }
  return open;
}
#endif
float lum(vec2 u){ return dot(texture2D(map,u).rgb,vec3(.33)); }
void main(){
  vec3 N=normalize(vN),T=normalize(vT),B=cross(N,T),V=normalize(cameraPosition-vW);
  float mu0=dot(N,S); vec3 n=N;
  vec3 col=texture2D(map,vUv).rgb; col=mix(vec3(dot(col,vec3(.4,.5,.1))),col,min(1.,gain*1.6))*gain;
  #if defined(EARTH) || defined(MOON)
    vec3 m=texture2D(nrm,vUv).xyz*2.-1.;
    #ifdef EARTH
    n=normalize(N+(T*m.x+B*m.y)*1.9);
    #else
    n=normalize(N*max(m.z,.2)+(T*m.x+B*m.y)*1.7);
    #endif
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
    if(zoom>0.){ vec3 cp=vec3(cu*vec2(2.,1.),0.); cp+=.0006*vec3(vn(cp*500.),vn(cp*500.+9.),0.);
      float w=abs(vn(cp*1100.)-.5)*.9+abs(vn(cp*2900.+4.)-.5)*.65+abs(vn(cp*7900.+2.)-.5)*.45+abs(vn(cp*21000.)-.5)*.3; w=.62-w; float body=smoothstep(.05,.75,raw);
      raw=mix(raw,clamp(body*1.35-(1.-body)*.25+(w-.05)*1.5*(1.-.6*smoothstep(.7,1.,body)),0.,1.),zoom*.85); }
    float tuft=zoom>0.?mix(1.,.80+.42*fbm(vec3(cu*vec2(5200.,2600.),3.)),zoom):1.;
    float c=smoothstep(.10,.80,raw); c*=c*.35+.65;
    // Clouds sit above the ground, so their shadows fall away from the Sun and stretch near sunset.
    vec2 off=vec2(dot(S,T)/max(.25,cos((vUv.y-.5)*3.1416)),dot(S,B)*2.)*.0011/max(mu0,.22);
    float cs=(smoothstep(.1,.95,texture2D(clouds,cu+off).r)*2.+smoothstep(.1,.95,texture2D(clouds,cu+off*1.7).r))/3.;
    float sea=texture2D(spec,vUv).r;
    col=mix(col,vec3(.0008,.0055,.026)+col*vec3(.05,.10,.17),sea*.94);
    float land=1.-sea; { float g=dot(col,vec3(.3,.55,.15)); vec3 lc=mix(vec3(g),col,.80)*vec3(1.08,.76,.55); lc=mix(lc,lc*vec3(1.05,.80,.70),smoothstep(.16,.42,g)); col=mix(col,lc*.92,land*(1.-smoothstep(.55,.85,g))); }
    if(zoom>0.) col*=1.+land*zoom*.7*(fbm(vec3(vUv*vec2(9000.,4500.),1.))-.47);
    lit=col*ndl*(1.-.72*cs*(1.-c))*1.45;
    // Sun glint: a tight mirror highlight broken up by waves, plus a faint wide sheen.
    vec3 w=vec3(vn(vW*0.+vec3(vUv*vec2(5200.,2600.),t*.2)),vn(vec3(vUv*vec2(2600.,1300.),t*.15+9.)),0.)-.5; w*=smoothstep(.0011,.0002,length(fwidth(vUv)));
    vec3 H=normalize(S+V),Nw=normalize(N+(T*w.x+B*w.y)*.05); float hn=max(dot(Nw,H),0.), fr=.03+.6*pow(1.-max(dot(V,H),0.),5.);
    lit+=vec3(1.,.93,.8)*(pow(hn,900.)*7.+pow(hn,110.)*.9)*fr*2.4*sea*(1.-c)*(1.-.6*cs)*smoothstep(0.,.12,mu0);
    vec3 warm=mix(vec3(1.,.5,.27),vec3(1.),smoothstep(0.,.26,mu0));
    float relief=1.-.38*clamp(texture2D(clouds,cu+off*.6).r-texture2D(clouds,cu).r,-.6,1.);
    lit=mix(lit,vec3(1.02,1.03,1.05)*relief*tuft*warm*max(mu0,0.)*smoothstep(-.02,.06,mu0),min(1.,c*1.02));
    float dark=1.-smoothstep(-.14,-.015,mu0);
    vec3 city=texture2D(night,vUv).rgb; lit+=pow(city,vec3(1.6))*vec3(1.,.70,.34)*dark*(1.-c*.8)*1.5+col*dark*.003;
    // Rayleigh haze: thin overhead, bluer toward the edge, warm along the day-night line.
    float path=.012+.74*pow(rim,4.5); vec3 haze=mix(vec3(1.,.45,.2),vec3(.16,.36,.80),smoothstep(-.02,.24,mu0));
    lit=lit*(1.-path*.55*smoothstep(-.05,.2,mu0))+haze*path*.95*smoothstep(-.09,.3,mu0);
  #else
    #ifdef AIRLESS
      // Bare dusty ground keeps its brightness out to the edge, which is why a full Moon looks flat.
      float nv=max(dot(n,V),.02), nl=max(dot(n,S),0.), day=smoothstep(-.01,.05,mu0);
      #ifdef RELIEF
        day=sunlit(vUv,vec3(dot(S,T),dot(S,B),mu0));
      #endif
      lit=col*(nl/(nl+nv)*1.25+nl*.55)*day*vec3(1.,.975,.95)+col*.0015;
    #else
      lit=col*ndl*1.32*shade+col*.0015;
      lit+=air*airK*(pow(rim,4.)*.42+.02)*smoothstep(-.08,.35,mu0)*shade;
      if(airK>0.&&flat_<.995) lit*=mix(1.,.6,pow(rim,3.));
      #ifdef RINGS
        // Sunlight bounced off the rings faintly fills Saturn's night side, and its air glows at the edge when lit from behind.
        float nite=1.-smoothstep(-.05,.1,mu0); lit+=col*vec3(1.,.86,.62)*.012*nite+vec3(.75,.66,.48)*pow(rim,14.)*pow(max(dot(-V,S),0.),6.)*.5;
      #endif
    #endif
  #endif
  gl_FragColor=vec4(lit,1.);
  #include <tonemapping_fragment>
  #include <colorspace_fragment>
}`

const AIR_FRAG = `uniform vec3 center,air,S; uniform float R,thick,airK; varying vec3 vW;
void main(){
  vec3 d=normalize(vW-cameraPosition); vec3 o=center-cameraPosition; float along=max(dot(o,d),0.);
  vec3 p=cameraPosition+d*along-center; float h=(length(p)/R-1.)/thick;
  if(h>1.||h<-.004/thick) discard; // below that, the planet itself is in the way
  float mu=dot(normalize(p),S), day=smoothstep(-.2,.3,mu);
  float dens=exp(-max(h,0.)*5.)*(1.-smoothstep(.7,1.,h));
  float fwd=pow(max(dot(d,S),0.),16.)*smoothstep(-.5,.05,mu);
  // Lowest air is pale, higher air is deeper blue, and the edge near sunset is orange.
  vec3 low=mix(vec3(.55,.20,.05),vec3(.62,.17,.02),smoothstep(0.,.10,h)); low=mix(low,vec3(.10,.30,.85),smoothstep(.14,.40,h));
  vec3 c=mix(low,mix(vec3(.62,.80,1.)*dot(air,vec3(.36)),air,smoothstep(0.,.4,h)),smoothstep(.02,.4,mu+.08));
  gl_FragColor=vec4(c*dens*airK*(day*.95+fwd*1.5),1.);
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
  const nrm = useTexture(earth ? 'earth_normal' : body.id === 'moon' ? 'moon_normal' : undefined, near, true), high = useTexture(body.id === 'moon' ? 'moon_height' : undefined, near, true), spec = useTexture(earth ? 'earth_spec' : undefined, true, true)
  const ring = useTexture(body.rings === 'saturn' ? 'saturn_ring' : undefined)
  const center = useMemo(() => new THREE.Vector3(), [])
  const mats = useMemo(() => {
    const air = new THREE.Color(body.atmosphere?.[0] ?? '#000'), thick = (body.atmosphere?.[1] ?? 1.01) - 1, S = new THREE.Vector3(1, 0, 0), flat = 1 - (body.flat ?? 0)
    const surface = new THREE.ShaderMaterial({
      vertexShader: VERT, fragmentShader: FRAG, defines: { ...(earth && { EARTH: 1 }), ...(!body.atmosphere && { AIRLESS: 1 }), ...(body.id === 'moon' && { MOON: 1, ...(quality !== 'low' && (quality === 'ultra' ? { RELIEF: 30, STEP: 1.17 } : { RELIEF: 20, STEP: 1.27 })) }), ...(body.rings === 'saturn' && { RINGS: 1 }) },
      uniforms: {
        map: { value: null }, night: { value: null }, clouds: { value: null }, nrm: { value: null }, spec: { value: null }, ring: { value: null }, high: { value: null },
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
  }, [body, center, earth, quality])
  Object.entries({ map, night, clouds, nrm, spec, ring, high }).forEach(([k, v]) => { mats.surface.uniforms[k].value = v })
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
  const seg = quality !== 'low' ? (body.parent ? 64 : earth ? 256 : 128) : body.parent ? 48 : earth ? 128 : 80
  return (
    <group ref={group}>
      <mesh ref={globe} material={mats.surface} scale={[1, mats.flat, 1]}><sphereGeometry args={[1, seg, seg / 2]} /></mesh>
      <group ref={tiltRef}>{body.rings && <Rings body={body} center={center} S={mats.S} />}</group>
      {mats.halo && <mesh material={mats.halo} renderOrder={3} scale={1 + mats.thick * 1.05}><sphereGeometry args={[1, 192, 96]} /></mesh>}
    </group>
  )
}
