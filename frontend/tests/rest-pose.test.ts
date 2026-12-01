import test from 'node:test'
import assert from 'node:assert/strict'
import * as THREE from 'three'
import { pointTool } from '../src/declaredPoints'
import { holdRestPose } from '../src/restPose'

// An arm along +x on two bones, bound the way the loader binds a skinned file, then placed in a scene under a moved,
// turned and scaled holder with an armature node between, as the viewer frames a model.
function arm() {
  const geometry = new THREE.BoxGeometry(2, 0.2, 0.2, 8, 1, 1)
  geometry.translate(1, 0, 0)
  const pos = geometry.attributes.position
  const index: number[] = []
  const weight: number[] = []
  for (let i = 0; i < pos.count; i++) {
    index.push(pos.getX(i) > 1 ? 1 : 0, 0, 0, 0)
    weight.push(1, 0, 0, 0)
  }
  geometry.setAttribute('skinIndex', new THREE.Uint16BufferAttribute(index, 4))
  geometry.setAttribute('skinWeight', new THREE.Float32BufferAttribute(weight, 4))
  const mesh = new THREE.SkinnedMesh(geometry, new THREE.MeshBasicMaterial())
  const upper = new THREE.Bone()
  const lower = new THREE.Bone()
  lower.position.set(1, 0, 0)
  upper.add(lower)
  const armature = new THREE.Group()
  armature.add(upper)
  const model = new THREE.Group()
  model.add(armature, mesh)
  model.updateWorldMatrix(true, true)
  mesh.bind(new THREE.Skeleton([upper, lower]), mesh.matrixWorld)
  const holder = new THREE.Group()
  holder.position.set(3, -1, 2)
  holder.rotation.y = 0.7
  holder.scale.setScalar(1.5)
  armature.rotation.x = 0.2
  holder.add(model)
  holder.updateWorldMatrix(true, true)
  return { holder, model, mesh, upper, lower }
}

// The furthest any point is drawn from where the geometry stores it, in the scene.
function offRest(mesh: THREE.SkinnedMesh): number {
  let top: THREE.Object3D = mesh
  while (top.parent) top = top.parent
  top.updateMatrixWorld(true) // as a render does: the mesh refreshes its bind inverse here
  const pos = mesh.geometry.attributes.position
  let worst = 0
  for (let i = 0; i < pos.count; i++) {
    const stored = new THREE.Vector3().fromBufferAttribute(pos, i)
    const drawn = mesh.applyBoneTransform(i, stored.clone())
    worst = Math.max(worst, drawn.applyMatrix4(mesh.matrixWorld).distanceTo(stored.applyMatrix4(mesh.matrixWorld)))
  }
  return worst
}

test('a held model is drawn on its stored geometry and gets its pose back', () => {
  const { model, mesh, upper, lower } = arm()
  upper.rotation.z = 0.9
  lower.rotation.z = -0.4
  lower.position.y = 0.3
  model.updateWorldMatrix(true, true)
  const posed = [upper, lower].map((b) => [...b.position.toArray(), ...b.quaternion.toArray(), ...b.scale.toArray()])
  assert.ok(offRest(mesh) > 0.5, 'the pose moves the arm away from the stored surface')

  const release = holdRestPose(model)
  assert.ok(release)
  assert.ok(offRest(mesh) < 1e-5, `drawn ${offRest(mesh)} from the stored surface`)

  release()
  const after = [upper, lower].map((b) => [...b.position.toArray(), ...b.quaternion.toArray(), ...b.scale.toArray()])
  assert.deepEqual(after, posed)
  assert.ok(offRest(mesh) > 0.5)
})

test('a model without a skeleton is left as it is', () => {
  const group = new THREE.Group()
  group.add(new THREE.Mesh(new THREE.BoxGeometry(), new THREE.MeshBasicMaterial()))
  assert.equal(holdRestPose(group), null)
})

test('placing a point holds the model still', () => {
  assert.equal(pointTool(() => {}).still, true)
})

// Some skeletons have a plain node between two skinned bones; it moves with the bone above it.
test('a bone under a helper node between two skinned bones is held too', () => {
  const { model, mesh, upper, lower } = arm()
  const helper = new THREE.Group()
  upper.add(helper)
  helper.position.set(0.4, 0, 0)
  helper.add(lower)
  lower.position.set(0.6, 0, 0)
  upper.rotation.z = 0.9
  lower.rotation.z = -0.4
  model.updateWorldMatrix(true, true)

  const release = holdRestPose(model)
  assert.ok(release)
  assert.ok(offRest(mesh) < 1e-5, `drawn ${offRest(mesh)} from the stored surface`)
  release()
  assert.ok(Math.abs(upper.rotation.z - 0.9) < 1e-9 && Math.abs(lower.rotation.z + 0.4) < 1e-9)
})
