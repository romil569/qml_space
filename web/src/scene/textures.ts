import { useEffect, useState } from 'react'
import * as THREE from 'three'
import { useStore } from '../store'

const cache = new Map<string, Promise<THREE.Texture>>()
export function loadTexture(name: string, level: 'high' | 'low', data = false) {
  const key = `${level}/${name}`
  if (!cache.has(key)) cache.set(key, new THREE.TextureLoader().loadAsync(`/textures/${key}.webp`).then((t) => {
    t.colorSpace = data ? THREE.NoColorSpace : THREE.SRGBColorSpace
    t.wrapS = THREE.RepeatWrapping
    t.anisotropy = level === 'high' ? 8 : 2
    return t
  }))
  return cache.get(key)!
}

export const blank = new THREE.DataTexture(new Uint8Array([0, 0, 0, 255]), 1, 1)
blank.needsUpdate = true

/** Shows the small map at once, then swaps in the large one when the viewer is close enough. */
export function useTexture(name: string | undefined, near = true, data = false) {
  const quality = useStore((s) => s.quality)
  const [tex, setTex] = useState<THREE.Texture>(blank)
  useEffect(() => {
    if (!name) return
    let live = true, high = false
    loadTexture(name, 'low', data).then((t) => live && !high && setTex(t))
    if (near && quality === 'high') loadTexture(name, 'high', data).then((t) => { high = true; if (live) setTex(t) })
    return () => { live = false }
  }, [name, near, quality, data])
  return tex
}
