/** Lets the light 2D page offer the gallery without loading the 3D engine. The flight code fills this in when it starts. */
export const pilot: { go: ((id: string) => void) | null; shoot: ((credit: boolean) => Promise<string>) | null } = { go: null, shoot: null }
export const flyTo = (id: string) => pilot.go?.(id)
