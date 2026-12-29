import { Component, Suspense, lazy, type ReactNode } from 'react'
import { useStore } from './store'
import { Flat } from './ui/Flat'

const Space = lazy(() => import('./Space'))
/** If the 3D scene can't start, show the 2D page instead of a blank screen. */
class Guard extends Component<{ children: ReactNode }> {
  componentDidCatch(e: unknown) { console.error(e); useStore.getState().set({ flat: true, panel: 'conjunction', eventId: null }) }
  static getDerivedStateFromError() { return {} }
  render() { return this.props.children }
}
export function App() {
  const flat = useStore((s) => s.flat)
  return flat ? <Flat /> : <Guard><Suspense fallback={<div className="loader"><h1>QML Space</h1><p>Loading…</p></div>}><Space /></Suspense></Guard>
}
