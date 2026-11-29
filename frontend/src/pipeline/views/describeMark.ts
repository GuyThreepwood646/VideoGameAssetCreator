// What "Describe a change" reads from the viewer: the marked texels, the direction the person is looking, and the
// model's own pictures, which are put back when marking ends.
import * as THREE from 'three'
import type { ViewerModel } from '../../viewerTool'

// The mark as RGBA bytes (white where marked), or null when nothing is marked.
export function markBytes(changed: Uint8Array): Uint8ClampedArray<ArrayBuffer> | null {
  const out = new Uint8ClampedArray(changed.length * 4)
  let any = false
  for (let i = 0; i < changed.length; i++) {
    const v = changed[i] ? 255 : 0
    if (v) any = true
    out[i * 4] = v
    out[i * 4 + 1] = v
    out[i * 4 + 2] = v
    out[i * 4 + 3] = 255
  }
  return any ? out : null
}

// The way the camera looks, in the model file's own axes. The viewer turns the model (turntable) inside a group that
// sits directly in the scene; that group's turn is taken back out.
export function viewInModel(mesh: THREE.Object3D, camera: THREE.Camera): [number, number, number] {
  let root: THREE.Object3D = mesh
  while (root.parent && !(root.parent as THREE.Scene).isScene) root = root.parent
  camera.updateMatrixWorld(true)
  root.updateMatrixWorld(true)
  const dir = camera.getWorldDirection(new THREE.Vector3())
  dir.applyQuaternion(root.getWorldQuaternion(new THREE.Quaternion()).invert()).normalize()
  return [dir.x, dir.y, dir.z]
}

// The camera the viewer draws with, taken as the meshes are drawn. stop() puts the meshes' hooks back.
export function watchCamera(model: ViewerModel): { camera: () => THREE.Camera | null; stop: () => void } {
  let seen: THREE.Camera | null = null
  const before = model.meshes.map((mesh) => mesh.onBeforeRender)
  model.meshes.forEach((mesh, i) => {
    mesh.onBeforeRender = function (...args) {
      seen = args[2]
      before[i].apply(this, args)
    }
  })
  return {
    camera: () => seen,
    stop: () => model.meshes.forEach((mesh, i) => (mesh.onBeforeRender = before[i])),
  }
}

type Saved = {
  material: THREE.MeshStandardMaterial
  map: THREE.Texture | null
  roughnessMap: THREE.Texture | null
  metalnessMap: THREE.Texture | null
  emissiveMap: THREE.Texture | null
  emissive: THREE.Color | null
  emissiveIntensity: number
}

// The pictures each textured material shows now; a paint session swaps them for its own.
export function snapshotMaterials(model: ViewerModel): Saved[] {
  const out: Saved[] = []
  for (const mesh of model.meshes) {
    const shown = model.texturedMaterial(mesh)
    for (const m of Array.isArray(shown) ? shown : [shown]) {
      const material = m as THREE.MeshStandardMaterial
      if (!material || !('map' in material) || out.some((s) => s.material === material)) continue
      out.push({
        material,
        map: material.map,
        roughnessMap: material.roughnessMap,
        metalnessMap: material.metalnessMap,
        emissiveMap: material.emissiveMap,
        emissive: material.emissive?.clone() ?? null,
        emissiveIntensity: material.emissiveIntensity,
      })
    }
  }
  return out
}

export function restoreMaterials(saved: Saved[]): void {
  for (const s of saved) {
    s.material.map = s.map
    s.material.roughnessMap = s.roughnessMap
    s.material.metalnessMap = s.metalnessMap
    s.material.emissiveMap = s.emissiveMap
    if (s.emissive) s.material.emissive.copy(s.emissive)
    s.material.emissiveIntensity = s.emissiveIntensity
    s.material.needsUpdate = true
  }
}
