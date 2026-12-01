// A skinned model shown in its rest pose for a while. Pointer tools pick on the rest geometry (viewerTool.ts), so while
// a point is being placed the model is drawn the same way and the person clicks what they see.
import * as THREE from 'three'

// Poses every skinned mesh under `model` so it is drawn exactly where its stored geometry is. Returns the call that puts
// the bones back as they were, or null when the model has no skinned mesh (a part that moves without a skeleton is
// picked where it is drawn already).
export function holdRestPose(model: THREE.Object3D): (() => void) | null {
  const meshes: THREE.SkinnedMesh[] = []
  model.traverse((o) => {
    if ((o as THREE.SkinnedMesh).isSkinnedMesh) meshes.push(o as THREE.SkinnedMesh)
  })
  if (!meshes.length) return null
  model.updateWorldMatrix(true, true)
  // Where each bone has to stand in the scene for its mesh to be drawn unbent.
  const wanted = new Map<THREE.Bone, THREE.Matrix4>()
  for (const mesh of meshes) {
    const unbind = mesh.matrixWorld.clone().multiply(mesh.bindMatrix.clone().invert())
    mesh.skeleton.bones.forEach((bone, i) => {
      if (!wanted.has(bone)) wanted.set(bone, unbind.clone().multiply(mesh.skeleton.boneInverses[i].clone().invert()))
    })
  }
  const before = [...wanted.keys()].map((bone) => ({ bone, position: bone.position.clone(), quaternion: bone.quaternion.clone(), scale: bone.scale.clone() }))
  // From the root down, each against where its parent stands now: a plain node between two bones has already moved
  // with the bone above it.
  const depth = (o: THREE.Object3D): number => (o.parent ? 1 + depth(o.parent) : 0)
  for (const [bone, world] of [...wanted].sort((a, b) => depth(a[0]) - depth(b[0]))) {
    const parent = bone.parent
    parent?.updateWorldMatrix(true, false)
    const under = parent ? parent.matrixWorld.clone() : new THREE.Matrix4()
    under.invert().multiply(world).decompose(bone.position, bone.quaternion, bone.scale)
  }
  model.updateWorldMatrix(false, true)
  return () => {
    for (const b of before) {
      b.bone.position.copy(b.position)
      b.bone.quaternion.copy(b.quaternion)
      b.bone.scale.copy(b.scale)
    }
    model.updateWorldMatrix(true, true)
  }
}
