/**
 * Deep-space places made from real photographs. The direction in the sky is real. Distance, size, tilt on screen and depth are artistic,
 * because the real distances are far too large to fly: the interface says so wherever they appear.
 */
export type Kind = 'nebula' | 'shell' | 'disc' | 'group' | 'field'
export type Deep = {
  id: string; name: string; group: 'Nebulae' | 'Galaxies' | 'Deep fields'; ra: number; dec: number; dist: number; h: number // distance from the Sun and picture height, in cinematic units
  aspect: number; depth: number; px: number; // px: height in pixels of the full-size layer
  kind: Kind; glow: string; size: [number, number] // depth is in picture heights, size is the gallery copy in pixels
  telescope: string; credit: string; source: string; licence: 'nasa' | 'cc'; about: string; colour: string; rows: [string, string][]; edits?: string
}
const W = 'https://science.nasa.gov/asset/webb/', H = 'https://esahubble.org/images/'
const IR = 'Infrared light, which eyes cannot see. Each wavelength was given a colour.'
const VIS = 'Taken through colour filters and combined. A camera or eye would see it much fainter.'
export const DEEP: Deep[] = [
  { id: 'cliffs', name: 'Cosmic Cliffs', group: 'Nebulae', ra: 159.246, dec: -58.617, dist: 11000, h: 2000, aspect: 4096 / 2372, depth: 0.6, px: 2372, kind: 'nebula', glow: '#c98a62', size: [3200, 1853],
    telescope: 'Webb', credit: 'NASA, ESA, CSA, STScI', source: `${W}cosmic-cliffs-in-the-carina-nebula-nircam-image/`, licence: 'nasa', colour: IR,
    about: 'The edge of a giant cavity in the Carina Nebula, carved into the gas by hot young stars above it.', rows: [['Type', 'Star-forming nebula'], ['Real distance', '7,600 light-years'], ['Real width shown', 'About 16 light-years'], ['Constellation', 'Carina']] },
  { id: 'pillars', name: 'Pillars of Creation', group: 'Nebulae', ra: 274.7, dec: -13.807, dist: 10500, h: 2500, aspect: 2718 / 4096, depth: 0.5, px: 4096, kind: 'nebula', glow: '#a07a58', size: [1386, 2400],
    telescope: 'Webb', credit: 'NASA, ESA, CSA, STScI; Image Processing: Joseph DePasquale (STScI), Anton Koekemoer (STScI), Alyssa Pagan (STScI)', source: `${W}pillars-of-creation-nircam-image/`, licence: 'nasa', colour: IR,
    about: 'Columns of cool gas and dust in the Eagle Nebula, where new stars are forming.', rows: [['Type', 'Star-forming nebula'], ['Real distance', '6,500 light-years'], ['Real width shown', 'About 8 light-years'], ['Constellation', 'Serpens']], edits: 'cropped at the top and bottom' },
  { id: 'ring', name: 'Southern Ring Nebula', group: 'Nebulae', ra: 151.744, dec: -40.433, dist: 9500, h: 1400, aspect: 4096 / 3815, depth: 0.8, px: 3815, kind: 'shell', glow: '#c0603c', size: [2577, 2400],
    telescope: 'Webb', credit: 'NASA, ESA, CSA, STScI', source: `${W}southern-ring-nebula-nircam-image/`, licence: 'nasa', colour: IR,
    about: 'Shells of gas thrown off by a dying star at the centre.', rows: [['Type', 'Planetary nebula'], ['Real distance', 'About 2,000 light-years'], ['Real width shown', 'About 1.4 light-years'], ['Constellation', 'Vela']] },
  { id: 'tarantula', name: 'Tarantula Nebula', group: 'Nebulae', ra: 84.677, dec: -69.101, dist: 14000, h: 1900, aspect: 4096 / 2369, depth: 0.6, px: 2369, kind: 'nebula', glow: '#a88a7c', size: [3200, 1850],
    telescope: 'Webb', credit: 'NASA, ESA, CSA, STScI, Webb ERO Production Team', source: `${W}tarantula-nebula-nircam-image/`, licence: 'nasa', colour: IR,
    about: 'A huge star nursery in the Large Magellanic Cloud, a small galaxy next to ours. Young stars have hollowed out its centre.', rows: [['Type', 'Star-forming nebula'], ['Real distance', '170,000 light-years'], ['Real width shown', 'About 340 light-years'], ['Constellation', 'Dorado']] },
  { id: 'orion', name: 'Orion Nebula', group: 'Nebulae', ra: 83.79, dec: -5.414, dist: 9000, h: 2600, aspect: 1, depth: 0.85, px: 4096, kind: 'nebula', glow: '#b0686c', size: [2400, 2400],
    telescope: 'Hubble', credit: 'NASA, ESA, M. Robberto (Space Telescope Science Institute/ESA) and the Hubble Space Telescope Orion Treasury Project Team', source: `${H}heic0601a/`, licence: 'cc', colour: VIS,
    about: 'A nearby star nursery, bright enough to see without a telescope. This photo holds more than 3,000 stars.', rows: [['Type', 'Star-forming nebula'], ['Real distance', 'About 1,500 light-years'], ['Stars in this photo', 'More than 3,000'], ['Constellation', 'Orion']] },
  { id: 'helix', name: 'Helix Nebula', group: 'Nebulae', ra: 337.416, dec: -20.839, dist: 9000, h: 2000, aspect: 1, depth: 0.8, px: 4096, kind: 'shell', glow: '#c07c4c', size: [2400, 2400],
    telescope: 'Hubble and Kitt Peak', credit: 'NASA, NOAO, ESA, the Hubble Helix Nebula Team, M. Meixner (STScI), and T.A. Rector (NRAO).', source: `${H}heic0307a/`, licence: 'cc', colour: VIS,
    about: 'Gas shed by a star like the Sun near the end of its life. It is a tunnel of gas seen almost end on.', rows: [['Type', 'Planetary nebula'], ['Real distance', 'About 650 light-years'], ['Real ring width', 'About 3 light-years'], ['Constellation', 'Aquarius']] },
  { id: 'centre', name: 'Centre of the Milky Way', group: 'Galaxies', ra: 266.42, dec: -29.0, dist: 16000, h: 2900, aspect: 2, depth: 0.7, px: 2048, kind: 'nebula', glow: '#8a60a8', size: [3200, 1600],
    telescope: 'Chandra, Hubble and Spitzer', credit: 'NASA, ESA, SSC, CXC, and STScI', source: 'https://science.nasa.gov/image-detail/hubble-spitzer-chandra-milkywaycenter-stsci-01evt5dw8r3b3vzyxy425t78dp/', licence: 'nasa', colour: 'X-rays from Chandra are blue and violet, near-infrared from Hubble is yellow, and infrared from Spitzer is red.',
    about: 'The heart of our own galaxy. Its black hole, Sagittarius A*, lies in the bright white area right of the middle.', rows: [['Type', 'Core of our galaxy'], ['Real distance', '26,000 light-years'], ['Black hole', 'About 4 million Suns'], ['Width in the sky', 'About half a degree']] },
  { id: 'andromeda', name: 'Andromeda Galaxy', group: 'Galaxies', ra: 10.932, dec: 41.386, dist: 16000, h: 2200, aspect: 4096 / 1618, depth: 0.95, px: 1618, kind: 'disc', glow: '#b09878', size: [3200, 748],
    telescope: 'Hubble', credit: 'NASA, ESA, B. Williams (University of Washington)', source: `${H}heic2501a/`, licence: 'cc', colour: VIS,
    about: 'The nearest large galaxy to ours. Hubble needed more than 600 snapshots to cover it.', rows: [['Type', 'Spiral galaxy'], ['Real distance', '2.5 million light-years'], ['Stars picked out', 'About 200 million'], ['Constellation', 'Andromeda']], edits: 'filled the blank rim of the mosaic with a soft glow' },
  { id: 'sombrero', name: 'Sombrero Galaxy', group: 'Galaxies', ra: 189.997, dec: -11.623, dist: 17000, h: 1800, aspect: 4096 / 2295, depth: 0.7, px: 2295, kind: 'disc', glow: '#b8a890', size: [3200, 1793],
    telescope: 'Hubble', credit: 'NASA/ESA and The Hubble Heritage Team (STScI/AURA)', source: `${H}opo0328a/`, licence: 'cc', colour: VIS,
    about: 'A galaxy seen almost edge on, with a dark ring of dust around a bright, wide bulge.', rows: [['Type', 'Spiral galaxy'], ['Real distance', 'About 30 million light-years'], ['Real width', 'About 50,000 light-years'], ['Constellation', 'Virgo']] },
  { id: 'whirlpool', name: 'Whirlpool Galaxy', group: 'Galaxies', ra: 202.468, dec: 47.213, dist: 18000, h: 2300, aspect: 4096 / 2843, depth: 0.55, px: 2843, kind: 'disc', glow: '#8a7f86', size: [3200, 2221],
    telescope: 'Hubble', credit: 'NASA, ESA, S. Beckwith (STScI), and The Hubble Heritage Team (STScI/AURA)', source: `${H}heic0506a/`, licence: 'cc', colour: VIS,
    about: 'A spiral galaxy seen face on, with a small companion passing at the end of one arm.', rows: [['Type', 'Spiral galaxy'], ['Real distance', 'About 25 million light-years'], ['Constellation', 'Canes Venatici']] },
  { id: 'quintet', name: "Stephan's Quintet", group: 'Galaxies', ra: 338.99, dec: 33.96, dist: 20000, h: 2400, aspect: 4096 / 3926, depth: 1.2, px: 3926, kind: 'group', glow: '#a08088', size: [2504, 2400],
    telescope: 'Webb', credit: 'NASA, ESA, CSA, STScI', source: `${W}stephans-quintet-nircam-and-miri-composite-image/`, licence: 'nasa', colour: IR,
    about: 'Four galaxies pulling on each other. The fifth, on the left, only looks close: it is seven times nearer to us.', rows: [['Type', 'Galaxy group'], ['Real distance', '290 million light-years'], ['Left galaxy, NGC 7320', '40 million light-years'], ['Real width shown', 'About 620,000 light-years'], ['Constellation', 'Pegasus']] },
  { id: 'deep', name: "Webb's First Deep Field", group: 'Deep fields', ra: 110.831, dec: -73.454, dist: 22000, h: 2300, aspect: 4014 / 4096, depth: 1.7, px: 4096, kind: 'field', glow: '#8c8478', size: [2352, 2400],
    telescope: 'Webb', credit: 'NASA, ESA, CSA, STScI', source: `${W}webbs-first-deep-field-nircam-image/`, licence: 'nasa', colour: IR,
    about: 'Thousands of galaxies in a patch of sky the size of a grain of sand held at arm’s length. The gravity of the cluster SMACS 0723 bends the light of galaxies behind it into arcs.', rows: [['Type', 'Galaxy cluster and beyond'], ['Distance to the cluster', 'About 4.24 billion light-years'], ['Constellation', 'Volans']] },
  { id: 'xdf', name: 'Hubble eXtreme Deep Field', group: 'Deep fields', ra: 53.162, dec: -27.792, dist: 22000, h: 2800, aspect: 4096 / 3573, depth: 1.8, px: 3573, kind: 'field', glow: '#8a8488', size: [2382, 2078],
    telescope: 'Hubble', credit: 'NASA, ESA, G. Illingworth, D. Magee, and P. Oesch (University of California, Santa Cruz), R. Bouwens (Leiden University), and the HUDF09 Team', source: `${H}heic1214a/`, licence: 'cc', colour: VIS,
    about: 'About 5,500 galaxies. The faintest are seen as they were when the Universe was less than 5% of its present age.', rows: [['Type', 'Deep field'], ['Galaxies', 'About 5,500'], ['Exposure', 'More than 2 million seconds'], ['Constellation', 'Fornax']] },
]
export const deepById = new Map(DEEP.map((d) => [d.id, d]))
