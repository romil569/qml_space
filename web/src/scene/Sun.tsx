import { useMemo, useRef } from 'react'
import { useFrame } from '@react-three/fiber'
import * as THREE from 'three'
import { SUN_RADIUS } from '../bodies'
import { useTexture } from './textures'
import { NOISE } from './glsl'

export function Sun() {
  const map = useTexture('sun')
  const corona = useRef<THREE.Mesh>(null!)
  const surface = useMemo(() => new THREE.ShaderMaterial({
    uniforms: { map: { value: null }, t: { value: 0 } },
    vertexShader: `varying vec2 vUv; varying vec3 vP; varying vec3 vN; varying vec3 vV;
      void main(){ vUv=uv; vP=normalize(position); vec4 w=modelMatrix*vec4(position,1.); vN=normalize(mat3(modelMatrix)*normal);
        vV=normalize(cameraPosition-w.xyz); gl_Position=projectionMatrix*viewMatrix*w; }`,
    fragmentShader: `uniform sampler2D map; uniform float t; varying vec2 vUv; varying vec3 vP; varying vec3 vN; varying vec3 vV; ${NOISE}
      void main(){
        float n=fbm(vP*5.+vec3(0.,t*.03,t*.02)); float m=fbm(vP*22.+n*2.-t*.05);
        vec2 uv=vUv+vec2(n,m)*.012;
        vec3 c=texture2D(map,uv).rgb;
        float mu=max(dot(normalize(vN),normalize(vV)),0.);
        float limb=.35+.65*pow(mu,.55);
        float gran=.72+.75*m; float hot=smoothstep(.55,.85,n);
        vec3 col=c*vec3(1.,.72,.42)*gran*limb*3.4+vec3(1.,.55,.18)*hot*2.2*limb+vec3(1.,.28,.05)*pow(1.-mu,3.)*1.4;
        gl_FragColor=vec4(col,1.);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }`,
  }), [])
  const glow = useMemo(() => new THREE.ShaderMaterial({
    uniforms: { t: { value: 0 } }, transparent: true, depthWrite: false, blending: THREE.AdditiveBlending,
    vertexShader: `varying vec2 p; void main(){ p=position.xy; gl_Position=projectionMatrix*modelViewMatrix*vec4(position,1.); }`,
    fragmentShader: `uniform float t; varying vec2 p; ${NOISE}
      void main(){
        float r=length(p)*5.; if(r>5.) discard; vec2 d=p/max(length(p),1e-4);
        float s=fbm(vec3(d*2.6,t*.02)), f=fbm(vec3(d*7.,r*.35-t*.05));
        float x=max(r-1.,0.);
        float inner=exp(-x*7.)*1.5, mid=exp(-x*(2.1-1.1*s))*(.18+.55*f*s), halo=.05/(1.+x*x*5.);
        float edge=1.-smoothstep(3.2,5.,r);
        float a=(inner+mid+halo)*edge*smoothstep(.9,1.,r);
        gl_FragColor=vec4(mix(vec3(1.,.52,.2),vec3(1.,.86,.66),exp(-x*2.5))*a*1.5,1.);
        #include <tonemapping_fragment>
        #include <colorspace_fragment>
      }`,
  }), [])
  surface.uniforms.map.value = map
  useFrame(({ camera, clock }) => {
    surface.uniforms.t.value = glow.uniforms.t.value = clock.elapsedTime
    corona.current.quaternion.copy(camera.quaternion)
  })
  return (
    <group>
      <mesh material={surface}><sphereGeometry args={[SUN_RADIUS, 96, 64]} /></mesh>
      <mesh ref={corona} material={glow} scale={SUN_RADIUS * 5} renderOrder={2}><planeGeometry args={[2, 2]} /></mesh>
    </group>
  )
}
