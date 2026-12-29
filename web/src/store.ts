import { create } from 'zustand'

export type Panel = 'none' | 'conjunction' | 'results' | 'circuit' | 'training' | 'gallery' | 'guide' | 'credits'
type State = {
  quality: 'ultra' | 'high' | 'low'; scale: 'cinematic' | 'true'; mute: boolean; card: boolean; view: 'chase' | 'cockpit'; flat: boolean; panel: Panel; ready: boolean; started: boolean; photo: boolean
  target: string | null; nearest: string; eventId: number | null; playing: boolean; progress: number; run: number; orbits: boolean
  set: (s: Partial<State>) => void
}
const q = new URLSearchParams(location.search)
const saved = (() => { try { return localStorage.getItem('qml-quality') } catch { return null } })()
export const webgl2 = (() => { try { return !!document.createElement('canvas').getContext('webgl2') } catch { return false } })()

export const useStore = create<State>((set) => ({
  quality: (['ultra', 'high', 'low'] as const).find((k) => k === (q.get('q') ?? saved)) ?? (matchMedia('(pointer: coarse)').matches ? 'low' : 'high'),
  scale: q.get('scale') === 'true' ? 'true' : 'cinematic', mute: (() => { try { return localStorage.getItem('qml-mute') === '1' } catch { return false } })(), card: false,
  photo: false, view: 'chase', flat: !webgl2 || q.get('mode') === '2d', panel: 'none', ready: false, started: q.has('debug'),
  target: null, nearest: 'earth', eventId: null, playing: true, progress: 0, run: 0, orbits: true,
  set: (s) => {
    if (s.quality) try { localStorage.setItem('qml-quality', s.quality) } catch { /* private mode */ }
    if (s.mute !== undefined) try { localStorage.setItem('qml-mute', s.mute ? '1' : '0') } catch { /* private mode */ }
    set(s)
  },
}))
