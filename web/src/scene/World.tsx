import { Suspense } from 'react'
import { Canvas } from '@react-three/fiber'
import { Bloom, EffectComposer, N8AO, SMAA, Vignette } from '@react-three/postprocessing'
import * as THREE from 'three'
import { Environment, Lightformer, PerformanceMonitor } from '@react-three/drei'
import { useMemo, useState } from 'react'
import { MOONS, PLANETS } from '../bodies'
import { useStore } from '../store'
import { Belt, Orbits } from './Belt'
import { Cockpit } from './Cockpit'
import { DeepSpace } from './Deep'
import { Encounter } from './Encounter'
import { Clock } from './Clock'
import { film } from './film'
import { Flight } from './Flight'
import { Planet } from './Planet'
import { Shuttle } from './Shuttle'
import { Snap } from './Snap'
import { Sky } from './Sky'
import { Sun } from './Sun'

export function World() {
  const quality = useStore((s) => s.quality), high = quality !== 'low', ultra = quality === 'ultra', curve = useMemo(film, [quality])
  const scale = useStore((s) => s.scale), orbits = useStore((s) => s.orbits), eventId = useStore((s) => s.eventId), cockpit = useStore((s) => s.view === 'cockpit') && eventId === null
  const paused = useStore((s) => s.panel === 'gallery') // the photos cover the scene, so let the graphics card rest
  const max = high ? Math.min(devicePixelRatio, ultra ? 2 : 1.5) : 1
  const [dpr, setDpr] = useState(max)
  return (
    <Canvas key={quality} frameloop={paused ? 'demand' : 'always'} dpr={Math.min(dpr, max)} shadows={high} camera={{ fov: 48, near: 0.03, far: 60000 }}
      gl={{ antialias: !high, powerPreference: 'high-performance', toneMapping: high ? THREE.NoToneMapping : THREE.CustomToneMapping }}
      onCreated={({ gl }) => { gl.setClearColor('#000') }}>
      <PerformanceMonitor onDecline={() => setDpr((d) => Math.max(0.75, d - 0.25))} onIncline={() => setDpr((d) => Math.min(max, d + 0.25))} />
      <Clock />
      <Snap />
      <Flight />
      <Sky />
      <DeepSpace />
      <Sun />
      {PLANETS.map((b) => <Planet key={b.id} body={b} />)}
      {MOONS.map((b) => <Planet key={b.id} body={b} />)}
      {scale === 'cinematic' && <Belt />}
      {orbits && <Orbits />}
      {cockpit && <Cockpit />}
      {eventId !== null && <Encounter id={eventId} />}
      <Suspense fallback={null}><Shuttle /></Suspense>
      {/* A dim, neutral room of light for reflections only. Real light comes from the Sun and the nearest planet. */}
      <Environment resolution={64} frames={1}>
        <color attach="background" args={['#06070a']} />
        <Lightformer form="rect" intensity={0.55} color="#e8ecf4" scale={[10, 8, 1]} position={[0, 9, 2]} rotation-x={-Math.PI / 2} />
        <Lightformer form="rect" intensity={0.34} color="#e8ecf4" scale={[8, 3, 1]} position={[0, 2, 9]} rotation-y={Math.PI} />
        <Lightformer form="rect" intensity={0.3} color="#dfe6f2" scale={[8, 3, 1]} position={[7, -3, -6]} rotation-y={-0.8} />
      </Environment>
      {high && (
        <EffectComposer multisampling={ultra ? 4 : 0} frameBufferType={THREE.HalfFloatType}>
          {ultra ? <N8AO aoRadius={0.05} distanceFalloff={0.6} intensity={2.2} halfRes /> : <></>}
          <Bloom mipmapBlur intensity={0.16} luminanceThreshold={1.3} luminanceSmoothing={0.3} radius={0.6} />
          <primitive object={curve} />
          <SMAA />
          <Vignette offset={0.2} darkness={0.22} />
        </EffectComposer>
      )}
    </Canvas>
  )
}
