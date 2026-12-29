import * as THREE from 'three'
import { Effect } from 'postprocessing'

/** Camera curve: colours stay as photographed up to 72% brightness, then roll off gently toward white, as film does. */
const CURVE = `vec3 film(vec3 c){ c=max(c,0.); float p=max(c.r,max(c.g,c.b)); if(p<.72) return c;
  float n=1.-.0784/(p+.28-.72); c*=n/p; return mix(vec3(n),c,1./(.12*(p-n)+1.)); }`
// The low setting has no post-processing, so the same curve goes in through Three's own hook.
THREE.ShaderChunk.tonemapping_pars_fragment = THREE.ShaderChunk.tonemapping_pars_fragment.replace('vec3 CustomToneMapping( vec3 color ) { return color; }', `${CURVE} vec3 CustomToneMapping( vec3 color ) { return film(toneMappingExposure*color); }`)
class FilmEffect extends Effect { constructor() { super('Film', `${CURVE} void mainImage(const in vec4 i,const in vec2 uv,out vec4 o){ o=vec4(film(i.rgb),i.a); }`) } }
export const film = () => new FilmEffect()
