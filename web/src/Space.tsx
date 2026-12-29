import { World } from './scene/World'
import { Hud } from './ui/Hud'
import * as flight from './scene/Flight'
import { sim } from './sim'
import { useStore } from './store'

if (new URLSearchParams(location.search).has('debug')) Object.assign(window, { sim, flight, store: useStore })
export default function Space() { return <><World /><Hud /></> }
