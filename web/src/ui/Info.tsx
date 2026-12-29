import { Shell } from './Bits'
const KEYS = [['Drag, or arrow keys', 'Steer'], ['W and S', 'More or less throttle'], ['Shift', 'Sci-fi boost while held'], ['Space', 'Brake'], ['A and D', 'Turn left and right'], ['Q and E', 'Roll'], ['C', 'Switch between outside and cockpit'], ['Right-drag, scroll', 'Look around the shuttle, zoom'], ['Esc', 'Close a panel']]
export function Guide({ onClose }: { onClose?: () => void }) {
  return (
    <Shell title="How to fly" onClose={onClose}>
      <dl className="keys">{KEYS.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
      <p>On a phone or tablet, use the stick on the left to steer and the buttons on the right for throttle.</p>
      <p>Autopilot flies you to any planet, the Moon, the Sun or the asteroid belt. Steering takes back control.</p>
      <h3>What is real and what isn't</h3>
      <p>Planets, the Moon and Jupiter's four big moons are at their real places for the date shown. They also tilt and turn as they really do. Other moons are placed for illustration.</p>
      <p>Cinematic scale compresses sizes and distances so you can see and reach everything. True scale, under Display, uses the real ones.</p>
      <p>The stars are real. The nebulae and the galaxy are at their real places but drawn much larger. Stars fade when a bright planet fills the view, as they do in real photos.</p>
      <p>The shuttle's steering jets are realistic. The big engine flames, warp streaks and travel speeds are science fiction. So is the sound, since space is silent.</p>
      <p>Every collision number and prediction comes from the project's backend, which uses real ESA data and the trained models.</p>
    </Shell>
  )
}
const A = ({ h, children }: { h: string; children: string }) => <a href={h} target="_blank" rel="noreferrer">{children}</a>
const PHOTOS = [
  ['Orion Nebula, Hubble', 'https://esahubble.org/images/heic0601a/', 'NASA, ESA, M. Robberto (Space Telescope Science Institute/ESA) and the Hubble Space Telescope Orion Treasury Project Team'],
  ['Whirlpool Galaxy, Hubble', 'https://esahubble.org/images/heic0506a/', 'NASA, ESA, S. Beckwith (STScI), and The Hubble Heritage Team (STScI/AURA)'],
  ['Cosmic Cliffs in the Carina Nebula, Webb. Infrared light with assigned colours', 'https://science.nasa.gov/asset/webb/cosmic-cliffs-in-the-carina-nebula-nircam-image/', 'NASA, ESA, CSA, STScI'],
]
const N = 'https://www.nasa.gov/', J = 'https://science.nasa.gov/photojournal/', I = 'https://images.nasa.gov/details/'
const REFS = [
  ['Earthset, Artemis II', `${N}image-detail/art002e009288/`, 'NASA'], ['Shadows at the Edge of Lunar Day', `${N}image-detail/amf-art002e009281/`, 'NASA'], ['Artemis II in Eclipse', `${N}image-detail/amf-art002e009301/`, 'NASA'], ['Apollo 8: Earthrise', `${N}image-article/apollo-8-earthrise/`, 'NASA'],
  ['The Blue Marble', `${N}image-article/blue-marble-view-from-apollo-17/`, 'NASA'], ['Good Morning, Earth!', `${N}image-article/good-morning-earth/`, 'NASA/Chris Williams'], ['Earth Awash in Lights of the Night', 'https://science.nasa.gov/earth/earth-observatory/earth-awash-in-lights-of-the-night-92912/', 'NASA, ISS Crew Earth Observations Facility and the Earth Science and Remote Sensing Unit, Johnson Space Center'],
  ['Sunspots', 'https://svs.gsfc.nasa.gov/11211', 'NASA/SDO/AIA/HMI/Goddard Space Flight Center'], ['Magnificent Outburst', `${J}magnificent-outburst/`, 'NASA/SDO'], ['Schiaparelli Hemisphere', `${J}schiaparelli-hemisphere/`, 'NASA/JPL/USGS'], ['Views of Martian Terrain', `${J}raw-natural-and-white-balanced-views-of-martian-terrain/`, 'NASA/JPL-Caltech/MSSS'],
  ['Cassini Jupiter Portrait', `${J}cassini-jupiter-portrait/`, 'NASA/JPL/Space Science Institute'], ["Jupiter's Colorful Cloud Belts", `${J}jupiters-colorful-cloud-belts/`, 'Enhanced image by Kevin M. Gill (CC-BY) based on images provided courtesy of NASA/JPL-Caltech/SwRI/MSSS'], ['Saturn ... Four Years On', `${J}saturn-four-years-on/`, 'NASA/JPL/Space Science Institute'], ['The Day the Earth Smiled', `${J}the-day-the-earth-smiled/`, 'NASA/JPL-Caltech/SSI'],
  ['Endeavour, STS-108', `${I}iss003e8272`, 'NASA'], ['Endeavour, STS-113', `${I}iss005e21543`, 'NASA'], ['Endeavour, STS-126', `${N}image-article/another-view-of-shuttle-endeavour/`, 'NASA'], ['Shuttle tail, STS-132', `${I}iss023e041581`, 'NASA (photographer: Oleg Kotov)'], ['Atlantis cockpit', `${I}KSC-99pp0441`, 'NASA'], ['Atlantis cockpit, wide view', `${I}KSC-99pp0412`, 'NASA'],
]
export function Credits({ onClose }: { onClose?: () => void }) {
  const cc = <A h="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</A>
  return (
    <Shell title="Credits" onClose={onClose}>
      <h3>Data</h3>
      <p><A h="https://zenodo.org/records/4463683">ESA Collision Avoidance Challenge dataset</A>, European Space Agency, {cc}. We grouped the warnings by event and prepared them for the models.</p>
      <h3>Not affiliated</h3>
      <p>NASA, ESA and the photographers did not make, review or endorse this project.</p>
      <h3>Planets and Saturn's rings</h3>
      <p>Maps by <A h="https://www.solarsystemscope.com/textures/">Solar System Scope</A>, {cc}. Resized and converted. We changed the colours of Mars, Jupiter and Saturn to match NASA photos.</p>
      <h3>Moon, stars and Milky Way</h3>
      <p>Moon colour and height maps from the <A h="https://svs.gsfc.nasa.gov/4720">CGI Moon Kit</A>: NASA's Scientific Visualization Studio.</p>
      <p>Stars and Milky Way from <A h="https://svs.gsfc.nasa.gov/4851">Deep Star Maps 2020</A>: NASA/Goddard Space Flight Center Scientific Visualization Studio.</p>
      <h3>Shuttle and the other moons</h3>
      <p>Model and maps from <A h="https://github.com/nasa/NASA-3D-Resources">NASA 3D Resources</A>, free of copyright. Converted, with two swapped side textures corrected and the NASA logo removed.</p>
      <h3>Nebulae and galaxy</h3>
      <p>Hubble photos from <A h="https://esahubble.org/">ESA/Hubble</A>, {cc}. We resized all three, darkened the backgrounds and faded the edges.</p>
      <ul>{PHOTOS.map(([n, h, c]) => <li key={n}><A h={h}>{n}</A>: {c}</li>)}</ul>
      <h3>Reference photos</h3>
      <p>We compared our colours, light and detail with these photos. They are not shown in the app.</p>
      <ul>{REFS.map(([n, h, c]) => <li key={n}><A h={h}>{n}</A>: {c}</li>)}</ul>
      <h3>Facts and positions</h3>
      <p>Facts from <A h="https://nssdc.gsfc.nasa.gov/planetary/factsheet/">NASA fact sheets</A>. Positions and rotation from <A h="https://github.com/cosinekitty/astronomy">Astronomy Engine</A>, MIT licence.</p>
      <h3>Software</h3>
      <p>React, Three.js, React Three Fiber, drei, postprocessing, Zustand and FastAPI are open source. GSAP is used under its <A h="https://gsap.com/standard-license">standard no-charge licence</A>. The typeface is Saira, under the SIL Open Font License.</p>
      <p>The satellite, debris, asteroids, Sun, cockpit, atmospheres, sound and Uranus's rings are made by this project's own code.</p>
    </Shell>
  )
}
