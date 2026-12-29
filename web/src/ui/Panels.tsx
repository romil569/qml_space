import { useStore, type Panel } from '../store'
import { Circuit } from './Circuit'
import { Conjunction } from './Conjunction'
import { Gallery } from './Gallery'
import { Credits, Guide } from './Info'
import { Results } from './Results'
import { Training } from './Training'

export const NAV: [Panel, string][] = [['gallery', 'Space Gallery'], ['conjunction', 'Conjunction Control'], ['results', 'Results'], ['circuit', 'Quantum circuit'], ['training', 'Training'], ['guide', 'How to fly'], ['credits', 'Credits']]
const MAP = { gallery: Gallery, conjunction: Conjunction, results: Results, circuit: Circuit, training: Training, guide: Guide, credits: Credits }
export function Panels({ closable = true }: { closable?: boolean }) {
  const panel = useStore((s) => s.panel), eventId = useStore((s) => s.eventId), set = useStore((s) => s.set)
  if (panel === 'none') return null
  const P = MAP[panel]
  // Closing the circuit returns to the event it was opened from.
  const close = () => set(panel !== 'conjunction' && eventId !== null ? { panel: 'conjunction' } : { panel: 'none', eventId: null })
  return <P onClose={closable ? close : undefined} />
}
