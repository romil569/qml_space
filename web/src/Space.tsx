import { World } from './scene/World'
import { Hud } from './ui/Hud'
import * as flight from './scene/Flight'
import { radius } from './ephemeris'
import { sim } from './sim'
import { useStore } from './store'

if (new URLSearchParams(location.search).has('debug')) Object.assign(window, { sim, flight, store: useStore, radiusOf: (id: string) => radius(id, useStore.getState().scale === 'true') })
export default function Space() { return <><World /><Hud /></> }
