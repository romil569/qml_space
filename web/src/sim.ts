import * as THREE from 'three'

/** Fast-changing flight state, kept outside React so nothing re-renders every frame. */
export const sim = {
  pos: new THREE.Vector3(),
  quat: new THREE.Quaternion(),
  speed: 0,
  throttle: 0,
  boost: false,
  time: 0,
  autopilot: 0, // 0..1 progress while engaged
  nearest: 'earth',
  nearestDist: 0,
  bodies: new Map<string, THREE.Vector3>(),
  prev: new Map<string, THREE.Vector3>(),
  input: { yaw: 0, pitch: 0, roll: 0, orbiting: false, brake: false, keys: new Set<string>(), stickX: 0, stickY: 0 },
}
