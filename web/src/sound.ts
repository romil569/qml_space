import { sim } from './sim'
import { useStore } from './store'

/** Quiet cabin sound made in the browser: air hum, engine rumble and thruster hiss. No audio files. */
let ctx: AudioContext | null = null, out: GainNode, engine: GainNode, hiss: GainNode, low: BiquadFilterNode
export function startSound() {
  if (ctx) { void ctx.resume(); return }
  try { ctx = new AudioContext() } catch { return }
  const c = ctx, buf = c.createBuffer(1, c.sampleRate * 3, c.sampleRate), d = buf.getChannelData(0)
  for (let i = 0; i < d.length; i++) d[i] = Math.random() * 2 - 1
  const noise = (type: BiquadFilterType, f: number, q: number, gain: number) => {
    const s = c.createBufferSource(), b = c.createBiquadFilter(), g = c.createGain()
    s.buffer = buf; s.loop = true; b.type = type; b.frequency.value = f; b.Q.value = q; g.gain.value = gain; s.connect(b).connect(g).connect(out); s.start(); return [g, b] as const
  }
  out = c.createGain(); out.gain.value = 0; out.connect(c.destination)
  noise('lowpass', 220, 0.4, 0.09)
  const o = c.createOscillator(), og = c.createGain(); o.frequency.value = 58; og.gain.value = 0.018; o.connect(og).connect(out); o.start()
  ;[engine, low] = noise('lowpass', 90, 0.8, 0); [hiss] = noise('bandpass', 2600, 0.6, 0)
  setInterval(() => {
    const s = useStore.getState(), t = c.currentTime, on = !s.mute && s.started && !s.flat && !document.hidden, j = sim.jet, k = sim.autopilot ? 0.5 + sim.warp * 0.5 : sim.throttle * (sim.boost ? 1 : 0.6)
    out.gain.setTargetAtTime(on ? 0.5 : 0, t, 0.15); engine.gain.setTargetAtTime(k * 0.5, t, 0.2); low.frequency.setTargetAtTime(80 + k * 160, t, 0.3)
    hiss.gain.setTargetAtTime(Math.min(1, Math.abs(j.yaw) + Math.abs(j.pitch) + Math.abs(j.roll) * 0.7 + j.brake) > 0.12 && !sim.autopilot ? 0.045 : 0, t, 0.03)
  }, 60)
}
