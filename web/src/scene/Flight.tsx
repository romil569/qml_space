import { useEffect, useRef } from 'react'
import { useFrame, useThree } from '@react-three/fiber'
import * as THREE from 'three'
import gsap from 'gsap'
import { ALL, UNIT_KM, byId } from '../bodies'
import { DEEP, deepById } from '../deep'
import { deepHeight, deepTurn, eyeOf } from '../deepmath'
import { radius } from '../ephemeris'
import { pilot } from './fly'
import { frame, sim } from '../sim'
import { useStore } from '../store'

export const CRUISE = 9, BOOST = 70
const X = new THREE.Vector3(1, 0, 0), Y = new THREE.Vector3(0, 1, 0), Z = new THREE.Vector3(0, 0, 1)
const a = new THREE.Vector3(), b = new THREE.Vector3(), q = new THREE.Quaternion(), m = new THREE.Matrix4()
const vel = { yaw: 0, pitch: 0, roll: 0, bank: 0 }
/** Third-person camera orbit, moved with the right mouse button. */
export const orbit = { yaw: 0, pitch: 0, zoom: 1 }
let trip: gsap.core.Tween | null = null

export function cancelAutopilot() {
  trip?.kill(); trip = null; sim.autopilot = 0; sim.warp = 0
  useStore.getState().set({ target: null })
}

/** Skips to the end of the current trip. Used by the automatic tests. */
export const finish = () => { trip?.progress(1) }

/** Fly a curved path to a body, easing in and out, and stop on its sunlit side. */
export function flyTo(id: string) {
  cancelAutopilot()
  const from = sim.pos.clone(), q0 = sim.quat.clone(), body = byId.get(id)
  const real = useStore.getState().scale === 'true', R = radius(id, real), sunR = radius('sun', real), now = () => sim.bodies.get(id) ?? a.set(0, 0, 0)
  const c0 = now().clone()
  const toSun = id === 'sun' ? from.clone().normalize() : c0.clone().negate().normalize()
  const side = new THREE.Vector3().crossVectors(toSun, Y).normalize()
  const away = body?.rings ? 4.6 : 3.1
  const offset = id === 'sun' ? toSun.multiplyScalar(R * 3.4) : toSun.multiplyScalar(R * away * 0.72).addScaledVector(side, R * away * 0.68).addScaledVector(Y, R * away * 0.2)
  const deep = deepById.get(id)
  if (deep) offset.set(0, 0, 1.1 * eyeOf(deep) * deepHeight(deep, real)).applyQuaternion(deepTurn(deep)) // arrive just behind the point where the photo lines up
  const end = c0.clone().add(offset), dist = from.distanceTo(end)
  // Bend the path up and out so that it clears the Sun.
  const mid = from.clone().add(end).multiplyScalar(0.5)
  const clear = mid.length() < sunR * 4 ? sunR * 4 : 0
  mid.addScaledVector(Y, dist * 0.1 + clear)
  const p = { t: 0 }, last = from.clone()
  // Slow, steady departure and arrival however long the trip is: a normalised S-curve that steepens with distance.
  const k = THREE.MathUtils.clamp(Math.log(dist / R) * 1.25, 3.2, 16), g = (x: number) => 1 / (1 + Math.exp(-k * (2 * x - 1))), g0 = g(0), g1 = g(1)
  useStore.getState().set({ target: id })
  sim.throttle = 0
  trip = gsap.to(p, {
    t: 1, duration: THREE.MathUtils.clamp(4 + Math.log2(1 + dist / R) * 0.9, 5, 16), ease: 'sine.inOut',
    onUpdate() {
      const t = (g(p.t) - g0) / (g1 - g0), u = 1 - t, e = now().clone().add(offset)
      sim.pos.set(0, 0, 0).addScaledVector(from, u * u).addScaledVector(mid, 2 * u * t).addScaledVector(e, t * t)
      sim.speed = sim.pos.distanceTo(last) / Math.max(gsap.ticker.deltaRatio(60) / 60, 1e-3); last.copy(sim.pos)
      a.copy(mid).sub(from).multiplyScalar(u).addScaledVector(b.copy(e).sub(mid), t).normalize().add(sim.pos)
      a.lerp(b.copy(now()), THREE.MathUtils.smoothstep(p.t, 0.45, 0.85))
      q.setFromRotationMatrix(m.lookAt(sim.pos, a, Y))
      sim.quat.copy(q0).slerp(q, THREE.MathUtils.smoothstep(p.t, 0, 0.22))
      sim.autopilot = Math.max(p.t, 1e-3); sim.warp = deep || dist > R * 12 ? THREE.MathUtils.smoothstep(p.t, 0.12, 0.35) * (1 - THREE.MathUtils.smoothstep(p.t, 0.62, 0.86)) : 0
    },
    onComplete() { sim.speed = 0; cancelAutopilot() },
  })
}

pilot.go = flyTo

/** Outside the planets there is far more room, so the shuttle flies faster, and eases off again beside each deep-space place. */
function room() {
  let k = 1; for (const d of DEEP) k = Math.min(k, a.copy(sim.bodies.get(d.id)!).sub(sim.pos).length() / d.h / 3)
  return 1 + 28 * THREE.MathUtils.smoothstep(sim.pos.length(), 5000, 7200) * Math.max(0.3, k)
}

export function Flight() {
  const { camera, gl } = useThree()
  const cam = useRef({ pos: new THREE.Vector3(), init: false, look: new THREE.Quaternion() })
  useEffect(() => {
    const el = gl.domElement, I = sim.input
    let id = -1, x0 = 0, y0 = 0, right = false
    const typing = (e: KeyboardEvent) => { const t = (e.target as HTMLElement).tagName; return /INPUT|SELECT|TEXTAREA/.test(t) || (/BUTTON|SUMMARY|^A$/.test(t) && /Space|Enter/.test(e.code)) }
    const kd = (e: KeyboardEvent) => {
      if (document.querySelector('dialog[open]')) return // the full-screen photo handles its own keys
      if (e.code === 'Escape') useStore.getState().set({ panel: 'none', eventId: null, photo: false })
      if (typing(e) || e.ctrlKey || e.metaKey || useStore.getState().eventId !== null) return
      if (/^(Arrow|Space)/.test(e.code)) e.preventDefault()
      I.keys.add(e.code)
      if (e.code === 'KeyC' && !e.repeat) { const s = useStore.getState(); s.set({ view: s.view === 'chase' ? 'cockpit' : 'chase' }) }
      if (e.code === 'KeyP' && !e.repeat) { const s = useStore.getState(); if (s.started) s.set({ photo: !s.photo, panel: 'none' }) }
      if (sim.autopilot && /^(Key[WASDQE]|Arrow)/.test(e.code)) cancelAutopilot()
    }
    const ku = (e: KeyboardEvent) => I.keys.delete(e.code)
    const blur = () => I.keys.clear()
    const pd = (e: PointerEvent) => { right = sim.input.orbiting = e.button === 2 || useStore.getState().photo; id = e.pointerId; x0 = e.clientX; y0 = e.clientY; el.setPointerCapture(id); (document.activeElement as HTMLElement)?.blur?.() }
    const pm = (e: PointerEvent) => {
      if (e.pointerId !== id) return
      if (right) { const f = sim.hide ? 0.3 : 1; orbit.yaw -= e.movementX * 0.006 * f; orbit.pitch = THREE.MathUtils.clamp(orbit.pitch + e.movementY * 0.005 * f, -1.2, 1.2); return }
      const r = Math.min(innerWidth, innerHeight) * 0.32
      I.yaw = THREE.MathUtils.clamp((e.clientX - x0) / r, -1, 1); I.pitch = THREE.MathUtils.clamp((e.clientY - y0) / r, -1, 1)
      if (sim.autopilot && Math.hypot(I.yaw, I.pitch) > 0.15) cancelAutopilot()
    }
    const pu = (e: PointerEvent) => { if (e.pointerId === id) { id = -1; I.orbiting = false; I.yaw = I.pitch = 0 } }
    const wh = (e: WheelEvent) => { orbit.zoom = THREE.MathUtils.clamp(orbit.zoom * Math.exp(e.deltaY * 0.001), 0.55, 3) }
    const cm = (e: Event) => e.preventDefault()
    el.addEventListener('wheel', wh, { passive: true }); el.addEventListener('contextmenu', cm)
    addEventListener('keydown', kd); addEventListener('keyup', ku); addEventListener('blur', blur)
    el.addEventListener('pointerdown', pd); el.addEventListener('pointermove', pm); el.addEventListener('pointerup', pu); el.addEventListener('pointercancel', pu)
    return () => {
      el.removeEventListener('wheel', wh); el.removeEventListener('contextmenu', cm)
      removeEventListener('keydown', kd); removeEventListener('keyup', ku); removeEventListener('blur', blur)
      el.removeEventListener('pointerdown', pd); el.removeEventListener('pointermove', pm); el.removeEventListener('pointerup', pu); el.removeEventListener('pointercancel', pu)
    }
  }, [gl])

  useFrame((_, raw) => {
    const dt = Math.min(raw, 0.05), I = sim.input, K = (c: string) => (I.keys.has(c) ? 1 : 0), s = useStore.getState()
    if (!s.started) { sim.input.keys.clear(); sim.throttle = 0 }
    if (s.eventId !== null) return // the encounter view owns the camera
    if (!sim.autopilot) {
      const c = THREE.MathUtils.clamp
      const yaw = c(I.yaw + I.stickX + K('ArrowRight') + K('KeyD') - K('ArrowLeft') - K('KeyA'), -1, 1)
      const pitch = c(I.pitch + I.stickY + K('ArrowDown') - K('ArrowUp'), -1, 1)
      const roll = K('KeyE') - K('KeyQ')
      const f = 1 - Math.exp(-dt * 3.2)
      // Thrusters fire to change the turn rate, so they puff again in the other direction to stop it.
      sim.jet.yaw = yaw * 0.85 - vel.yaw; sim.jet.pitch = pitch * 0.75 - vel.pitch; sim.jet.roll = roll * 1.4 - vel.roll; sim.jet.brake = (K('Space') || I.brake) && sim.speed > 0.05 ? 1 : 0
      vel.yaw += (yaw * 0.85 - vel.yaw) * f; vel.pitch += (pitch * 0.75 - vel.pitch) * f; vel.roll += (roll * 1.4 - vel.roll) * f
      sim.quat.multiply(q.setFromAxisAngle(Y, -vel.yaw * dt)).multiply(q.setFromAxisAngle(X, -vel.pitch * dt)).multiply(q.setFromAxisAngle(Z, -vel.roll * dt)).normalize()
      sim.throttle = c(sim.throttle + (K('KeyW') - K('KeyS')) * dt * 0.7, 0, 1)
      if (K('Space') || I.brake) sim.throttle = Math.max(0, sim.throttle - dt * 2.5)
      sim.boost = !!(K('ShiftLeft') || K('ShiftRight')) || sim.input.keys.has('TouchBoost')
      const real = s.scale === 'true'
      // In true scale the distances are enormous, so speed grows with height above the nearest body.
      const want = sim.throttle * (real ? Math.max(0.08, sim.nearestDist * (sim.boost ? 0.9 : 0.12)) : (sim.boost ? BOOST : CRUISE) * room())
      sim.speed += (want - sim.speed) * (1 - Math.exp(-dt * (want > sim.speed ? 0.9 : 1.7)))
      sim.pos.addScaledVector(a.set(0, 0, -1).applyQuaternion(sim.quat), sim.speed * dt)
      for (const id of ['sun', ...ALL.map((o) => o.id)]) { const c0 = sim.bodies.get(id)!, R = radius(id, real), r = id === 'sun' ? R * 1.5 : real ? R * 1.03 : R * 1.08 + 0.8; if (a.copy(sim.pos).sub(c0).length() < r) sim.pos.copy(c0).addScaledVector(a.normalize(), r) }
      const far = real ? 3e10 / UNIT_KM : 32000
      if (sim.pos.length() > far) sim.pos.setLength(far)
    }
    if (sim.autopilot) sim.jet.yaw = sim.jet.pitch = sim.jet.roll = sim.jet.brake = 0
    // The shuttle is the centre of the drawn world. True scale also shrinks it to its real 37 m beside the planets.
    frame.origin.copy(sim.pos); frame.K = s.scale === 'true' ? 8135 : 1; frame.near = s.scale === 'true' ? 2500 : 12000
    vel.bank += ((sim.autopilot ? 0 : vel.yaw) - vel.bank) * (1 - Math.exp(-dt * 3))
    const C = cam.current
    if (sim.hide) { camera.position.set(0, 0, 0); camera.quaternion.copy(sim.quat); camera.quaternion.multiply(q.setFromAxisAngle(Y, orbit.yaw)).multiply(q.setFromAxisAngle(X, -orbit.pitch)); frame.cam.set(0, 0, 0); const c = camera as THREE.PerspectiveCamera; c.fov = Math.min(100, sim.fov * orbit.zoom); c.updateProjectionMatrix(); return }
    if (s.view === 'cockpit') {
      // Look around from the commander's seat with the right mouse button. The view drifts back when you fly.
      if (!sim.input.orbiting && (sim.throttle > 0 || sim.autopilot)) { const k = Math.exp(-dt * 1.2); orbit.yaw *= k; orbit.pitch *= k }
      camera.position.set(0, 0, 0)
      camera.quaternion.copy(sim.quat).multiply(q.setFromAxisAngle(Y, orbit.yaw)).multiply(q.setFromAxisAngle(X, -0.23 - orbit.pitch)).multiply(q.setFromAxisAngle(Z, vel.bank * 0.03)); C.init = false
    } else {
      const stretch = 1 + sim.warp * 0.3 + (sim.boost ? 0.12 * sim.throttle : 0)
      if (sim.speed > 3 && !sim.input.orbiting) { const k = Math.exp(-dt * 0.8); orbit.yaw *= k; orbit.pitch *= k }
      const e = 0.26 + orbit.pitch, d = 1.8 * stretch * orbit.zoom
      b.set(Math.sin(orbit.yaw) * Math.cos(e) * d, Math.sin(e) * d, Math.cos(orbit.yaw) * Math.cos(e) * d)
      if (!C.init) { C.look.copy(sim.quat); C.init = true }
      C.look.slerp(sim.quat, 1 - Math.exp(-dt * 3.4))
      camera.position.copy(b.applyQuaternion(C.look))
      camera.quaternion.copy(C.look).multiply(q.setFromAxisAngle(Y, orbit.yaw)).multiply(q.setFromAxisAngle(X, 0.115 - e)).multiply(q.setFromAxisAngle(Z, vel.bank * 0.12))
    }
    const p = camera as THREE.PerspectiveCamera, fov = (s.view === 'cockpit' ? 66 : 48) + sim.warp * 22 + (sim.boost && !sim.autopilot ? 6 * sim.throttle : 0)
    if (Math.abs(p.fov - fov) > 0.05) { p.fov += (fov - p.fov) * Math.min(1, dt * 3); p.updateProjectionMatrix() }
    frame.cam.copy(camera.position)
  }, -5)
  return null
}
