// The brush ring: a flat ring on the model under the pointer, drawn at the stroke's own radius so the ring
// marks exactly the area Brush, Smudge or Eraser will change. The ring lives in the 3D scene, so zoom and the model's
// size need no projection maths: the ring scales with the view the same way the surface does.
import * as THREE from 'three'

// The ring is a band from this share of the radius out to the radius itself, so its outer edge is the stroke edge.
const RING_INNER = 0.96
const RING_SEGMENTS = 48
// A hair off the surface along the normal, so the band does not sink into the picture.
const LIFT_SHARE = 0.01

// The radius the ring shows (metres on the model), or null when the chosen tool changes no area under the pointer.
// Fill and Eyedropper have no brush area; Brush, Smudge and Eraser use the same radius the stroke uses.
export function brushRingRadius(s: { mode: string; radius: number }): number | null {
  return s.mode === 'paint' || s.mode === 'smudge' || s.mode === 'erase' ? s.radius : null
}

// A unit ring, scaled to the radius when it is placed, so a size change needs no new geometry.
export function makeBrushRing(): THREE.Mesh {
  const geometry = new THREE.RingGeometry(RING_INNER, 1, RING_SEGMENTS)
  const material = new THREE.MeshBasicMaterial({ color: 0xffffff, transparent: true, opacity: 0.9, depthTest: false, depthWrite: false, side: THREE.DoubleSide })
  const ring = new THREE.Mesh(geometry, material)
  ring.renderOrder = 999
  ring.visible = false
  ring.raycast = () => {} // the ring is an overlay, never a paint target
  return ring
}

const _z = new THREE.Vector3(0, 0, 1)

// Lays the ring flat on the surface at point, facing along normal, at the given radius (world units, as the stroke).
export function placeBrushRing(ring: THREE.Mesh, point: THREE.Vector3, normal: THREE.Vector3, radius: number): void {
  ring.position.copy(point).addScaledVector(normal, radius * LIFT_SHARE)
  ring.quaternion.setFromUnitVectors(_z, normal)
  ring.scale.setScalar(radius)
  ring.visible = true
}
