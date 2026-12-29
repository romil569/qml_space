import { Shell } from './Bits'
const KEYS = [['Drag, or arrow keys', 'Steer'], ['W and S', 'More or less throttle'], ['Shift', 'Boost while held'], ['Space', 'Brake'], ['A and D', 'Turn left and right'], ['Q and E', 'Roll'], ['C', 'Switch between outside and cockpit'], ['Right-drag, scroll', 'Look around the shuttle, zoom'], ['Esc', 'Close a panel']]
export function Guide({ onClose }: { onClose?: () => void }) {
  return (
    <Shell title="How to fly" onClose={onClose}>
      <dl className="keys">{KEYS.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
      <p>On a phone or tablet, use the stick on the left to steer and the buttons on the right for throttle.</p>
      <p>Autopilot flies you to any planet, the Moon, the Sun or the asteroid belt. Steering takes back control.</p>
      <h3>What is real and what isn't</h3>
      <p>Planet sizes and distances are compressed so you can see and reach everything. Orbits and rotation run faster than in life, and moon positions are not today's.</p>
      <p>Every collision number and prediction comes from the project's backend, which uses real ESA data and the trained models.</p>
    </Shell>
  )
}
const A = ({ h, children }: { h: string; children: string }) => <a href={h} target="_blank" rel="noreferrer">{children}</a>
const PHOTOS = [
  ['Orion Nebula', 'https://esahubble.org/images/heic0601a/', 'NASA, ESA, M. Robberto (Space Telescope Science Institute/ESA) and the Hubble Space Telescope Orion Treasury Project Team'],
  ['Westerlund 2', 'https://esahubble.org/images/heic1509a/', 'NASA, ESA, the Hubble Heritage Team (STScI/AURA), A. Nota (ESA/STScI), and the Westerlund 2 Science Team'],
  ['Whirlpool Galaxy', 'https://esahubble.org/images/heic0506a/', 'NASA, ESA, S. Beckwith (STScI), and The Hubble Heritage Team (STScI/AURA)'],
  ['Messier 82', 'https://esahubble.org/images/heic0604a/', 'NASA, ESA and the Hubble Heritage Team (STScI/AURA). Acknowledgment: J. Gallagher (University of Wisconsin), M. Mountain (STScI) and P. Puxley (NSF).'],
]
export function Credits({ onClose }: { onClose?: () => void }) {
  const cc = <A h="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</A>
  return (
    <Shell title="Credits" onClose={onClose}>
      <h3>Data</h3>
      <p><A h="https://zenodo.org/records/4463683">ESA Collision Avoidance Challenge dataset</A>, European Space Agency, {cc}. We grouped the warnings by event and prepared them for the models.</p>
      <h3>Planets, Sun, Moon, Milky Way and Saturn's rings</h3>
      <p>Maps by <A h="https://www.solarsystemscope.com/textures/">Solar System Scope</A>, {cc}. Resized and converted.</p>
      <h3>Shuttle and the other moons</h3>
      <p>Model and maps from <A h="https://github.com/nasa/NASA-3D-Resources">NASA 3D Resources</A>, free of copyright. Converted, with two mislabelled side textures swapped. NASA does not endorse this project.</p>
      <h3>Nebulae and galaxies</h3>
      <p>Photos from <A h="https://esahubble.org/">ESA/Hubble</A>, {cc}. We resized them, darkened the backgrounds and faded the edges. Their places in this sky are not their real ones.</p>
      <ul>{PHOTOS.map(([n, h, c]) => <li key={n}><A h={h}>{n}</A>: {c}</li>)}</ul>
      <h3>Software</h3>
      <p>React, Three.js, React Three Fiber, drei, postprocessing, Zustand and FastAPI are open source. GSAP is used under its <A h="https://gsap.com/standard-license">standard no-charge licence</A>. The typeface is Saira, under the SIL Open Font License.</p>
      <p>The satellite, debris, asteroids, Sun surface, atmospheres and Uranus's rings are drawn by this project's own code.</p>
    </Shell>
  )
}
