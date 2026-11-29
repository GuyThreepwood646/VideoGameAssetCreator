import test from 'node:test'
import assert from 'node:assert/strict'
import * as THREE from 'three'
import { brushRingRadius, makeBrushRing, placeBrushRing } from '../src/paint/brushRing'

test('the ring has the stroke radius for Brush, Smudge and Eraser, and none for Fill or Eyedropper', () => {
  for (const mode of ['paint', 'smudge', 'erase']) assert.equal(brushRingRadius({ mode, radius: 0.037 }), 0.037, mode)
  for (const mode of ['fill', 'pick']) assert.equal(brushRingRadius({ mode, radius: 0.037 }), null, mode)
})

test('a new ring is hidden and never a raycast target', () => {
  const ring = makeBrushRing()
  assert.equal(ring.visible, false)
  const hits: THREE.Intersection[] = []
  ring.raycast(new THREE.Raycaster(), hits)
  assert.equal(hits.length, 0)
})

test('placing the ring sets its outer edge to the stroke radius, lying on the surface facing the normal', () => {
  const ring = makeBrushRing()
  const point = new THREE.Vector3(1, 2, 3)
  const normal = new THREE.Vector3(0, 1, 0)
  placeBrushRing(ring, point, normal, 0.05)
  assert.equal(ring.visible, true)
  assert.ok(Math.abs(ring.scale.x - 0.05) < 1e-12 && Math.abs(ring.scale.y - 0.05) < 1e-12)
  // The ring's own normal (+Z) turns to the surface normal.
  const facing = new THREE.Vector3(0, 0, 1).applyQuaternion(ring.quaternion)
  assert.ok(facing.distanceTo(normal) < 1e-9, `facing ${facing.x}, ${facing.y}, ${facing.z}`)
  // Lifted a hair off the surface along the normal only.
  assert.ok(Math.abs(ring.position.x - 1) < 1e-12 && Math.abs(ring.position.z - 3) < 1e-12)
  assert.ok(ring.position.y > 2 && ring.position.y < 2.01)
})
