import { useMemo } from 'react'
import * as THREE from 'three'
import type { Body } from '../bodies'
import { useTexture } from './textures'

/** Inner and outer ring edges in planet radii. */
export const RING = { saturn: [1.24, 2.27] as [number, number], uranus: [1.64, 2.02] as [number, number] }

export function Rings({ body, center }: { body: Body; center: THREE.Vector3 }) {
  const saturn = body.rings === 'saturn'
  const map = useTexture(saturn ? 'saturn_ring' : undefined)
  const [a, b] = RING[body.rings!]
  const mat = useMemo(() => new THREE.ShaderMaterial({
    side: THREE.DoubleSide, transparent: true, depthWrite: false, defines: saturn ? { SATURN: 1 } : {},
    uniforms: { map: { value: null }, center: { value: center }, R: { value: body.radius }, r: { value: new THREE.Vector2(a, b).multiplyScalar(body.radius) } },
    vertexShader: `varying vec3 vW; varying vec3 vN; void main(){ vec4 w=modelMatrix*vec4(position,1.); vW=w.xyz; vN=normalize(mat3(modelMatrix)*normal); gl_Position=projectionMatrix*viewMatrix*w; }`,
    fragmentShader: `uniform sampler2D map; uniform vec3 center; uniform float R; uniform vec2 r; varying vec3 vW; varying vec3 vN;
      float band(float u,float c,float w){ return smoothstep(w,0.,abs(u-c)); }
      void main(){
        vec3 q=vW-center; float u=(length(q)-r.x)/(r.y-r.x); if(u<0.||u>1.) discard;
        #ifdef SATURN
          vec4 c=texture2D(map,vec2(u,.5));
        #else
          float k=band(u,.05,.012)*.35+band(u,.16,.012)*.35+band(u,.32,.014)*.45+band(u,.44,.014)*.4+band(u,.62,.012)*.35+band(u,.75,.012)*.35+band(u,.95,.035)*.8;
          vec4 c=vec4(vec3(.5,.55,.6),k);
        #endif
        vec3 S=normalize(-vW),V=normalize(cameraPosition-vW);
        float d=dot(-q,S); float miss=length(q+S*max(d,0.));
        float shadow=d>0.?smoothstep(R*.985,R*1.02,miss):1.;
        float same=dot(vN,S)*dot(vN,V)>0.?1.:.42;
        float fwd=pow(max(dot(-V,S),0.),6.);
        gl_FragColor=vec4(c.rgb*(.03+1.5*shadow*(same+fwd*.8)),c.a*.96);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }`,
  }), [a, b, body.radius, center, saturn])
  mat.uniforms.map.value = map
  return <mesh rotation={[-Math.PI / 2, 0, 0]} material={mat} renderOrder={1}><ringGeometry args={[a * body.radius, b * body.radius, 256, 1]} /></mesh>
}
