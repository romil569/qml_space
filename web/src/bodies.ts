export type Body = {
  id: string; name: string; radius: number; orbit: number; angle: number; period: number
  tilt: number; spin: number; tex: string; parent?: string; incl?: number
  atmosphere?: [string, number, number]; bump?: number; gain?: number; rings?: 'saturn' | 'uranus'; fact?: string
}

/** Sizes and distances are compressed so everything can be reached; the interface says so. */
export const SUN_RADIUS = 130
export const PLANETS: Body[] = [
  { id: 'mercury', name: 'Mercury', radius: 8, orbit: 430, angle: 2.4, period: 5200, tilt: 0.03, spin: 0.004, tex: 'mercury', bump: 1.2 },
  { id: 'venus', name: 'Venus', radius: 18.5, orbit: 660, angle: 4.1, period: 8200, tilt: 177.4, spin: 0.003, tex: 'venus', atmosphere: ['#f3d9a0', 1.05, 0.9] },
  { id: 'earth', name: 'Earth', radius: 20, orbit: 960, angle: 0.55, period: 12000, tilt: 23.4, spin: 0.01, tex: 'earth_day', atmosphere: ['#5aa7ff', 1.045, 1.25] },
  { id: 'mars', name: 'Mars', radius: 11.5, orbit: 1330, angle: 5.35, period: 17000, tilt: 25.2, spin: 0.01, tex: 'mars', bump: 0.9, atmosphere: ['#e8a27a', 1.03, 0.45] },
  { id: 'jupiter', name: 'Jupiter', radius: 82, orbit: 2250, angle: 1.35, period: 30000, tilt: 3.1, spin: 0.022, tex: 'jupiter', atmosphere: ['#e6cdb0', 1.02, 0.4] },
  { id: 'saturn', name: 'Saturn', radius: 68, orbit: 3150, angle: 3.3, period: 42000, tilt: 26.7, spin: 0.02, tex: 'saturn', rings: 'saturn', atmosphere: ['#f0dcb0', 1.02, 0.4] },
  { id: 'uranus', name: 'Uranus', radius: 38, orbit: 4000, angle: 5.9, period: 56000, tilt: 97.8, spin: 0.014, tex: 'uranus', rings: 'uranus', atmosphere: ['#a8e6ee', 1.03, 0.55] },
  { id: 'neptune', name: 'Neptune', radius: 37, orbit: 4700, angle: 2.75, period: 70000, tilt: 28.3, spin: 0.015, tex: 'neptune', atmosphere: ['#5f8dff', 1.035, 0.8] },
]
const moon = (id: string, name: string, parent: string, radius: number, orbit: number, angle: number, period: number, bump = 1, incl = 0.03): Body =>
  ({ id, name, parent, radius, orbit, angle, period, tilt: 0, spin: 0, tex: id, bump, incl })
export const MOONS: Body[] = [
  moon('moon', 'Moon', 'earth', 5.4, 92, 2.62, 2600, 1.4, 0.09),
  moon('phobos', 'Phobos', 'mars', 0.7, 21, 1, 500), moon('deimos', 'Deimos', 'mars', 0.45, 33, 3.4, 900),
  moon('io', 'Io', 'jupiter', 5.7, 150, 0.4, 1400), moon('europa', 'Europa', 'jupiter', 4.9, 200, 2.5, 2000, 0.6),
  moon('ganymede', 'Ganymede', 'jupiter', 8.2, 270, 4.3, 2900), moon('callisto', 'Callisto', 'jupiter', 7.6, 350, 5.6, 4200),
  moon('enceladus', 'Enceladus', 'saturn', 1.8, 195, 0.9, 1300, 0.6), moon('tethys', 'Tethys', 'saturn', 2.4, 220, 2.2, 1700),
  moon('dione', 'Dione', 'saturn', 2.5, 246, 3.9, 2100), moon('rhea', 'Rhea', 'saturn', 3.2, 280, 5.2, 2600),
  { ...moon('titan', 'Titan', 'saturn', 8, 340, 1.6, 3400, 0), atmosphere: ['#e0b070', 1.07, 0.7], gain: 0.42 }, moon('iapetus', 'Iapetus', 'saturn', 3, 430, 4.6, 5200, 1, 0.26),
  moon('titania', 'Titania', 'uranus', 2.9, 105, 0.7, 2100), moon('oberon', 'Oberon', 'uranus', 2.8, 135, 3.3, 2900),
  moon('triton', 'Triton', 'neptune', 4.3, 110, 2, 2300, 0.8, 0.4),
]
export const ALL = [...PLANETS, ...MOONS]
export const byId = new Map(ALL.map((b) => [b.id, b]))
