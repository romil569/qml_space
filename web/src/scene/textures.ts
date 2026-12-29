import { useEffect, useState } from 'react'
import * as THREE from 'three'
import { useStore } from '../store'

/** Loading progress, read a few times a second by the start screen. Telling React about every single file can overload it. */
export const loading = { done: 0, total: 0 }
THREE.DefaultLoadingManager.onStart = THREE.DefaultLoadingManager.onProgress = (_, done, total) => { loading.done = done; loading.total = total }

const cache = new Map<string, Promise<THREE.Texture>>()
export function loadTexture(name: string, level: 'ultra' | 'high' | 'low' | null, data = false) {
  const key = level ? `textures/${level}/${name}` : name
  if (!cache.has(key)) cache.set(key, new THREE.TextureLoader().loadAsync(`/${key}.webp`).then((t) => {
    t.colorSpace = data ? THREE.NoColorSpace : THREE.SRGBColorSpace
    t.wrapS = level ? THREE.RepeatWrapping : THREE.ClampToEdgeWrapping
    t.anisotropy = level === 'low' ? 2 : level === 'high' ? 8 : 16
    return t
  }))
  return cache.get(key)!
}

export const blank = new THREE.DataTexture(new Uint8Array([0, 0, 0, 255]), 1, 1)
blank.needsUpdate = true

/** Maps that also come in an 8K version, used only on Ultra. */
const ULTRA = new Set(['earth_day', 'earth_clouds', 'earth_night', 'mercury', 'mars', 'moon', 'moon_normal', 'jupiter', 'milkyway'])
/** Shows the small map at once, then swaps in larger ones as they arrive, once the viewer is close enough. */
export function useTexture(name: string | undefined, near = true, data = false) {
  const quality = useStore((s) => s.quality)
  const [tex, setTex] = useState<THREE.Texture>(blank)
  useEffect(() => {
    if (!name) return
    let live = true, best = -1
    const levels = (['low', 'high', 'ultra'] as const).slice(0, !near || quality === 'low' ? 1 : quality === 'ultra' && ULTRA.has(name) ? 3 : 2)
    void (async () => { for (const [i, l] of levels.entries()) { try { const t = await loadTexture(name, l, data); if (live && i > best) { best = i; setTex(t) } } catch { /* keep the smaller map */ } if (!live) return } })()
    return () => { live = false }
  }, [name, near, quality, data])
  return tex
}
