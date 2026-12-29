import { useEffect, useState } from 'react'

export type Metric = { mean: number; sd: number }
export type Model = { key: string; name: string; role: string; about: string }
type Key = 'recall' | 'precision' | 'f2' | 'pr_auc'
export type Scored = Model & { metrics: Record<Key, Metric>; f2_interval: [number, number]; counts: { caught: number; missed: number; false_alarms: number } }
export type Round = { events: number; high_risk: number; runs: number; models: Scored[]; quantum_minus: Record<string, { gain: number; low: number; high: number }> }
export type Results = {
  unused: Round; training: Round
  first_round: { events: number; high_risk: number; runs: number; models: { key: string; name: string; metrics: Record<Key, Metric> }[] }
}
export type Warning = { time_to_tca: number; risk: number; max_risk_estimate: number | null; miss_distance: number | null; relative_speed: number | null; mahalanobis_distance: number | null }
export type EventDetail = {
  id: number; object_type: string; true_risk: number; latest_risk: number; high_risk: boolean; threshold: number; cutoff_days: number
  geometry: Record<string, number>; warnings: Warning[]; predictions: (Model & { runs: number; alerts: number; score: number | null })[]
}
export type EventRow = { id: number; object_type: string; latest_risk: number; rule_alert: boolean; high_risk: boolean; warnings: number }
export type Circuit = {
  event_id: number; run_index: number; runs: number; circuits: number; start: number; qubits: number; layers: number; parameters: number; features: string[]; inputs: number[]
  weights: number[][][]; threshold: number; angles: number[]; stages: number[][]; score: number
}
export type Training = { events: number; high_risk: number; curve: { step: number; val_pr_auc: number; train_loss: number; val_loss: number }[] }

const cache = new Map<string, Promise<unknown>>()
export function get<T>(url: string): Promise<T> {
  if (!cache.has(url)) {
    const p = fetch(url).then((r) => { if (!r.ok) throw new Error(String(r.status)); return r.json() })
    p.catch(() => cache.delete(url)); cache.set(url, p)
  }
  return cache.get(url) as Promise<T>
}
export function useApi<T>(url: string | null) {
  const [s, set] = useState<{ url: string | null; data?: T; error?: boolean }>({ url: null }), [n, retry] = useState(0)
  useEffect(() => {
    if (!url) return
    let live = true
    set((o) => ({ ...o, error: false }))
    get<T>(url).then((data) => live && set({ url, data }), () => live && set({ url, error: true }))
    return () => { live = false }
  }, [url, n])
  return { ...s, stale: s.url !== url, retry: () => retry((k) => k + 1) }
}
export const kind = (t: string) => ({ DEBRIS: 'Debris', PAYLOAD: 'Other satellite', 'ROCKET BODY': 'Rocket body' })[t] ?? 'Unidentified object'
