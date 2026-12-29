import { create } from 'zustand'

export type Panel = 'none' | 'conjunction' | 'results' | 'circuit' | 'training' | 'guide' | 'credits'
type State = {
  quality: 'high' | 'low'; view: 'chase' | 'cockpit'; flat: boolean; panel: Panel; ready: boolean; started: boolean
  target: string | null; nearest: string; eventId: number | null; playing: boolean; progress: number; run: number; orbits: boolean
  set: (s: Partial<State>) => void
}
const q = new URLSearchParams(location.search)
const saved = (() => { try { return localStorage.getItem('qml-quality') } catch { return null } })()
export const webgl2 = (() => { try { return !!document.createElement('canvas').getContext('webgl2') } catch { return false } })()

export const useStore = create<State>((set) => ({
  quality: (q.get('q') ?? saved ?? (matchMedia('(pointer: coarse)').matches ? 'low' : 'high')) === 'low' ? 'low' : 'high',
  view: 'chase', flat: !webgl2 || q.get('mode') === '2d', panel: 'none', ready: false, started: q.has('debug'),
  target: null, nearest: 'earth', eventId: null, playing: true, progress: 0, run: 0, orbits: true,
  set: (s) => {
    if (s.quality) try { localStorage.setItem('qml-quality', s.quality) } catch { /* private mode */ }
    set(s)
  },
}))
