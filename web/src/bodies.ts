/** The scene's unit: Earth is 20 units in radius in both modes. */
export const EARTH_KM = 6378.137, UNIT_KM = EARTH_KM / 20, AU_KM = 149597870.7
export type Body = {
  km: number; /** equatorial radius */ au: number; /** mean distance: AU for planets, km for moons */ days: number; /** orbital period */ flat?: number
  id: string; name: string; radius: number; orbit: number; angle: number; tex: string; parent?: string; incl?: number
  atmosphere?: [string, number, number]; bump?: number; gain?: number; rings?: 'saturn' | 'uranus'; fact?: string
}

/** Sizes and distances are compressed so everything can be reached; the interface says so. */
export const SUN_RADIUS = 130, SUN_KM = 695700
export const PLANETS: Body[] = [
  { id: 'mercury', km: 2439.5, au: 0.387, days: 87.97, flat: 0, name: 'Mercury', radius: 8, orbit: 430, angle: 0, tex: 'mercury', bump: 1.2 },
  { id: 'venus', km: 6052, au: 0.723, days: 224.7, flat: 0, name: 'Venus', radius: 18.5, orbit: 660, angle: 0, tex: 'venus', atmosphere: ['#f3d9a0', 1.025, 0.7] },
  { id: 'earth', km: 6378.137, au: 1, days: 365.26, flat: 0.00335, name: 'Earth', radius: 20, orbit: 960, angle: 0, tex: 'earth_day', atmosphere: ['#6fb2ff', 1.02, 1] },
  { id: 'mars', km: 3396, au: 1.524, days: 687, flat: 0.00589, name: 'Mars', radius: 11.5, orbit: 1330, angle: 0, tex: 'mars', bump: 0.9, atmosphere: ['#e8b08a', 1.015, 0.4] },
  { id: 'jupiter', km: 71492, au: 5.204, days: 4331, flat: 0.06487, name: 'Jupiter', radius: 82, orbit: 2250, angle: 0, tex: 'jupiter', atmosphere: ['#e6cdb0', 1.02, 0.4] },
  { id: 'saturn', km: 60268, au: 9.573, days: 10747, flat: 0.09796, name: 'Saturn', radius: 68, orbit: 3150, angle: 0, tex: 'saturn', rings: 'saturn', atmosphere: ['#f0dcb0', 1.02, 0.4] },
  { id: 'uranus', km: 25559, au: 19.165, days: 30589, flat: 0.02293, name: 'Uranus', radius: 38, orbit: 4000, angle: 0, tex: 'uranus', rings: 'uranus', atmosphere: ['#a8e6ee', 1.03, 0.55] },
  { id: 'neptune', km: 24764, au: 30.18, days: 59800, flat: 0.01708, name: 'Neptune', radius: 37, orbit: 4700, angle: 0, tex: 'neptune', atmosphere: ['#5f8dff', 1.035, 0.8] },
]
const moon = (id: string, name: string, parent: string, km: number, au: number, days: number, radius: number, orbit: number, angle: number, bump = 1, incl = 0): Body =>
  ({ id, name, parent, km, au, days, radius, orbit, angle, tex: id, bump, incl })
/** Real radius, distance and period from NASA fact sheets, then the compressed radius and distance used in Cinematic mode. */
export const MOONS: Body[] = [
  moon('moon', 'Moon', 'earth', 1737.4, 384400, 27.322, 5.4, 92, 0, 1.4, 5.1),
  moon('phobos', 'Phobos', 'mars', 11.2, 9378, 0.31891, 0.7, 21, 1, 1, 1.1),
  moon('deimos', 'Deimos', 'mars', 6.3, 23459, 1.26244, 0.45, 33, 3.4, 1, 1.8),
  moon('io', 'Io', 'jupiter', 1821.5, 421800, 1.769138, 5.7, 150, 0.4, 1, 0),
  moon('europa', 'Europa', 'jupiter', 1560.8, 671100, 3.551181, 4.9, 200, 2.5, 0.6, 0),
  moon('ganymede', 'Ganymede', 'jupiter', 2631.2, 1070400, 7.154553, 8.2, 270, 4.3, 1, 0),
  moon('callisto', 'Callisto', 'jupiter', 2410.3, 1882700, 16.689017, 7.6, 350, 5.6, 1, 0),
  moon('enceladus', 'Enceladus', 'saturn', 252, 238020, 1.370218, 1.8, 195, 0.9, 0.6, 0),
  moon('tethys', 'Tethys', 'saturn', 531, 294660, 1.887802, 2.4, 220, 2.2, 1, 1.86),
  moon('dione', 'Dione', 'saturn', 561, 377400, 2.736915, 2.5, 246, 3.9, 1, 0.02),
  moon('rhea', 'Rhea', 'saturn', 763, 527040, 4.5175, 3.2, 280, 5.2, 1, 0.35),
  { ...moon('titan', 'Titan', 'saturn', 2575, 1221870, 15.945421, 8, 340, 1.6, 0, 0.33), atmosphere: ['#e0b070', 1.05, 0.7], gain: 0.42 },
  moon('iapetus', 'Iapetus', 'saturn', 735, 3560850, 79.330183, 3, 430, 4.6, 1, 14.72),
  moon('titania', 'Titania', 'uranus', 788.9, 436300, 8.705867, 2.9, 105, 0.7, 1, 0.08),
  moon('oberon', 'Oberon', 'uranus', 761.4, 583500, 13.463234, 2.8, 135, 3.3, 1, 0.07),
  moon('triton', 'Triton', 'neptune', 1353.4, 354760, 5.876854, 4.3, 110, 2, 0.8, 157.345),
]
export const ALL = [...PLANETS, ...MOONS]
export const byId = new Map(ALL.map((b) => [b.id, b]))
