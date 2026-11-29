import test from 'node:test'
import assert from 'node:assert/strict'
import * as THREE from 'three'
import { markBytes, restoreMaterials, snapshotMaterials, viewInModel, watchCamera } from '../src/pipeline/views/describeMark'
import type { ViewerModel } from '../src/viewerTool'

test('the mark is white where the picture changed, and nothing marked gives no picture', () => {
  assert.equal(markBytes(new Uint8Array([0, 0])), null)
  assert.deepEqual([...markBytes(new Uint8Array([0, 1]))!], [0, 0, 0, 255, 255, 255, 255, 255])
})

test('the view direction is given in the model axes, with the turntable turn taken out', () => {
  const scene = new THREE.Scene()
  const turn = new THREE.Group()
  const mesh = new THREE.Mesh()
  turn.add(mesh)
  scene.add(turn)
  const camera = new THREE.PerspectiveCamera()
  camera.position.set(0, 0, 3)
  camera.lookAt(0, 0, 0)
  const near = (a: number[], b: number[]) => a.forEach((v, i) => assert.ok(Math.abs(v - b[i]) < 1e-6, `${a} against ${b}`))
  near(viewInModel(mesh, camera), [0, 0, -1])
  // The model turned a quarter round: the camera in front of it now looks along the model's own x axis.
  turn.rotation.y = Math.PI / 2
  near(viewInModel(mesh, camera), [1, 0, 0])
})

test('the camera is read as the meshes draw, and the hooks and pictures are put back', () => {
  const picture = new THREE.Texture()
  const material = new THREE.MeshStandardMaterial({ map: picture })
  const mesh = new THREE.Mesh(new THREE.BufferGeometry(), material)
  const own = mesh.onBeforeRender
  const model = { meshes: [mesh], texturedMaterial: () => material } as unknown as ViewerModel
  const watch = watchCamera(model)
  assert.equal(watch.camera(), null)
  const camera = new THREE.PerspectiveCamera()
  const draw = mesh.onBeforeRender as unknown as (...a: unknown[]) => void
  draw.call(mesh, null, null, camera)
  assert.equal(watch.camera(), camera)
  watch.stop()
  assert.equal(mesh.onBeforeRender, own)
  const saved = snapshotMaterials(model)
  material.map = new THREE.Texture()
  material.emissive.set(0xffffff)
  restoreMaterials(saved)
  assert.equal(material.map, picture)
  assert.equal(material.emissive.getHex(), 0)
})
