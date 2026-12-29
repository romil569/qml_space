/** Facts from NASA's Planetary Fact Sheet and Sun Fact Sheet (National Space Science Data Center). */
const SHEET = 'https://nssdc.gsfc.nasa.gov/planetary/factsheet/'
export type Facts = { rows: [string, string][]; source: string; note?: string }
const planet = (mass: string, km: number, g: number, rot: string, dist: string, year: string, temp: string, moons: number, tilt: number, note?: string): Facts => ({
  source: SHEET, note, rows: [['Diameter', `${km.toLocaleString('en-US')} km`], ['Mass', `${mass} × 10²⁴ kg`], ['Gravity', `${g} m/s²`], ['Turns once in', rot], ['Average distance from Sun', dist], ['Year', year], ['Average temperature', `${temp} °C`], ['Moons', String(moons)], ['Tilt', `${tilt}°`]],
})
export const FACTS: Record<string, Facts> = {
  sun: { source: `${SHEET}sunfact.html`, note: 'Up close you see it through an orange filter, as in NASA’s sunspot images. Its real colour is white.', rows: [['Diameter', '1,391,400 km'], ['Mass', '1,988,400 × 10²⁴ kg'], ['Surface temperature', '5,772 K'], ['Turns once in', '25.4 days'], ['Type of star', 'G2 V'], ['Tilt', '7.25°']] },
  mercury: planet('0.330', 4879, 3.7, '58.7 days', '57.9 million km', '88 days', '167', 0, 0.034),
  venus: planet('4.87', 12104, 8.9, '243 days, backwards', '108.2 million km', '224.7 days', '464', 0, 177.4),
  earth: planet('5.97', 12756, 9.8, '23.9 hours', '149.6 million km', '365.2 days', '15', 1, 23.4, 'The clouds come from one fixed map, not today’s weather.'),
  moon: { source: SHEET, note: 'Hills and craters use heights measured by NASA’s Lunar Reconnaissance Orbiter.', rows: [['Diameter', '3,475 km'], ['Mass', '0.073 × 10²⁴ kg'], ['Gravity', '1.6 m/s²'], ['Turns once in', '27.3 days'], ['Average distance from Earth', '384,000 km'], ['Average temperature', '−20 °C'], ['Tilt', '6.7°']] },
  mars: planet('0.642', 6792, 3.7, '24.6 hours', '228.0 million km', '687 days', '−65', 2, 25.2),
  jupiter: planet('1,898', 142984, 23.1, '9.9 hours', '778.5 million km', '4,331 days', '−110', 95, 3.1),
  saturn: planet('568', 120536, 9.0, '10.7 hours', '1,432 million km', '10,747 days', '−140', 274, 26.7),
  uranus: planet('86.8', 51118, 8.7, '17.2 hours, backwards', '2,867 million km', '30,589 days', '−195', 28, 97.8),
  neptune: planet('102', 49528, 11.0, '16.1 hours', '4,515 million km', '59,800 days', '−200', 16, 28.3),
}
