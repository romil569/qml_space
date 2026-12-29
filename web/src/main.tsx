import { createRoot } from 'react-dom/client'
import { App } from './App'
import './style.css'
import { sim } from './sim'
import * as flight from './scene/Flight'
import { useStore } from './store'

createRoot(document.getElementById('root')!).render(<App />)
if (new URLSearchParams(location.search).has('debug')) Object.assign(window, { sim, flight, store: useStore })
