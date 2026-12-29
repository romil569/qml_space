import { useMemo, useRef } from 'react'
import { useFrame } from '@react-three/fiber'
import * as THREE from 'three'
import type { Body } from '../bodies'
import { NOISE } from './glsl'
import { useTexture } from './textures'

const tmp = new THREE.Vector3()
/** Inner and outer edges in planet radii. Saturn's are fitted so the Cassini division and Encke gap fall at NASA's measured radii. */
export const RING = { saturn: [1.162, 2.335] as [number, number], uranus: [1.64, 2.02] as [number, number] }

export function Rings({ body, center, S }: { body: Body; center: THREE.Vector3; S: THREE.Vector3 }) {
  const saturn = body.rings === 'saturn'
  const map = useTexture(saturn ? 'saturn_ring' : undefined)
  const mesh = useRef<THREE.Mesh>(null!)
  const [a, b] = RING[body.rings!]
  const mat = useMemo(() => new THREE.ShaderMaterial({
    side: THREE.DoubleSide, transparent: true, depthWrite: false, defines: saturn ? { SATURN: 1 } : {},
    uniforms: { map: { value: null }, center: { value: center }, S: { value: S }, R: { value: 1 }, flat_: { value: 1 - (body.flat ?? 0) }, r: { value: new THREE.Vector2(a, b) } },
    vertexShader: `varying vec3 vW; varying vec3 vN; void main(){ vec4 w=modelMatrix*vec4(position,1.); vW=w.xyz; vN=normalize(mat3(modelMatrix)*normal); gl_Position=projectionMatrix*viewMatrix*w; }`,
    fragmentShader: `uniform sampler2D map; uniform vec3 center,S; uniform float R,flat_; ${NOISE} uniform vec2 r; varying vec3 vW; varying vec3 vN;
      float band(float u,float c,float w){ return smoothstep(w,0.,abs(u-c)); }
      void main(){
        vec3 q=(vW-center)/R; float u=(length(q)-r.x)/(r.y-r.x); if(u<0.||u>1.) discard;
        #ifdef SATURN
          vec4 c=texture2D(map,vec2(u,.5)); float rr=length(q);
          // Fine ringlets that the photo-based map is too coarse to hold. They fade out with distance.
          float fw=fwidth(rr), fine=(vn(vec3(rr*420.,1.,2.))-.5)*smoothstep(.0013,.0003,fw)+(vn(vec3(rr*1500.,3.,2.))-.5)*.8*smoothstep(.0004,.0001,fw);
          c.a=clamp(c.a*(1.+fine*.75),0.,1.); c.rgb=c.rgb/max(.35,max(c.r,max(c.g,c.b)))*mix(.42,.86,c.a)*(1.+fine*.3);
          c.rgb=mix(c.rgb,vec3(dot(c.rgb,vec3(.333)))*vec3(1.08,1.,.88),.65);
          c.a*=1.-smoothstep(.0016,.0008,abs(rr-2.265))*.9;
        #else
          float k=band(u,.05,.012)*.35+band(u,.16,.012)*.35+band(u,.32,.014)*.45+band(u,.44,.014)*.4+band(u,.62,.012)*.35+band(u,.75,.012)*.35+band(u,.95,.035)*.8;
          vec4 c=vec4(vec3(.5,.55,.6),k);
        #endif
        vec3 V=normalize(cameraPosition-vW);
        // Shadow of the flattened planet: stretch space along the axis until the planet is a unit ball.
        float sq=1./flat_-1.; vec3 qe=q+vN*dot(q,vN)*sq, Se=normalize(S+vN*dot(S,vN)*sq);
        float d=dot(-qe,Se), miss=length(qe+Se*max(d,0.)), shadow=d>0.?smoothstep(.992,1.008,miss):1.;
        float same=dot(vN,S)*dot(vN,V)>0.?1.:.42;
        float fwd=pow(max(dot(-V,S),0.),6.);
        gl_FragColor=vec4(c.rgb*(.03+1.5*shadow*(same+fwd*.8)),c.a*.96);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }`,
  }), [a, b, body.flat, center, S, saturn])
  mat.uniforms.map.value = map
  useFrame(() => { mat.uniforms.R.value = mesh.current.getWorldScale(tmp).x })
  return <mesh ref={mesh} rotation={[-Math.PI / 2, 0, 0]} material={mat} renderOrder={1}><ringGeometry args={[a, b, 360, 1]} /></mesh>
}
