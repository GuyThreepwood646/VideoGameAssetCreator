// Painting on the 3D preview (WP-22): the session that owns the picture layers of one loaded model, and the viewer tool
// that turns pointer spots into brush dabs. Painting is for this page only until a save (WP-23).
//
// Four kinds of picture can be painted: the colour picture, the shine picture (roughness, stored as roughness: shine is 1
// minus it), the metal picture (shine and metal are the two channels of the model's metallic-roughness picture, each read
// as a grey picture of its own) and the glow picture, a grey picture that starts empty and holds the glow strength laid
// down by hand (see glowByte); the save lights the colour under it by that strength.
import * as THREE from 'three'
import type { SurfaceHit, ToolView, ViewerModel, ViewerTool } from '../viewerTool'
import { fillRegion, paintDab, smudgeDab, type Brush, type Dab, type DabTarget } from './paintDab'
import { composeGlow } from '../glowMap'
import { brushRingRadius } from './brushRing'
import { shapeBox, shapeCentres, type Pt, type ShapeKind } from './shapes'
import { drawShapePreview, removeShapePreview } from './shapePreview'
import { PaintLayer, type PaintTargetName, type StrokeRecord } from './paintLayer'

export type PaintMode = 'paint' | 'erase' | 'pick' | 'smudge' | 'fill' | 'circle' | 'rect'
// Circle and Rectangle paint a shape dragged on the picture (shapes.ts); smudge and fill are the other brush modes.
export function isShapeMode(mode: PaintMode): mode is 'circle' | 'rect' {
  return mode === 'circle' || mode === 'rect'
}
export type PaintTarget = PaintTargetName
export type PaintSettings = {
  mode: PaintMode
  target: PaintTarget // which picture the brush paints: the colour, the shine, the metal or the glow
  rgb: [number, number, number]
  radius: number // metres on the model
  hardness: number // 0 soft to 1 hard
  strength: number // 0 to 1 (for smudge: how far the colour drags)
  match: number // 0 to 1: how close a colour must be to the clicked one for Fill
  shine: number // 0 matt to 1 shiny (WP-32)
  metal: number // 0 not metal to 1 metal (WP-32)
  glow: number // 0 no glow to 1 full glow
  faceOnly: boolean
  mirror: boolean
  shapeFilled: boolean // Circle and Rectangle: filled, or an outline one brush diameter wide
}
export const DEFAULT_PAINT: PaintSettings = {
  mode: 'paint',
  target: 'colour',
  rgb: [178, 58, 58],
  radius: 0.02,
  hardness: 0.6,
  strength: 1,
  match: 0.12,
  shine: 0.5,
  metal: 0,
  glow: 1,
  faceOnly: false,
  mirror: false,
  shapeFilled: true,
}

// The grey level that stands for a glow strength in the glow picture: 0 is a texel the glow brush never touched, 1 to 255
// is a strength from 0 to 1. The eraser lays down 1 (strength 0), so an erased texel differs from an untouched one and
// the save can switch off glow that the model already had.
export function glowByte(strength: number): number {
  return 1 + Math.round(Math.min(Math.max(strength, 0), 1) * 254)
}

// The value the brush lays down for the chosen picture: an sRGB colour, or a grey level for shine, metal and glow.
export function targetRgb(s: PaintSettings): [number, number, number] {
  if (s.target === 'glow') {
    const v = glowByte(s.mode === 'erase' ? 0 : s.glow)
    return [v, v, v]
  }
  if (s.target === 'shine') {
    const v = Math.round((1 - s.shine) * 255)
    return [v, v, v]
  }
  if (s.target === 'metal') {
    const v = Math.round(s.metal * 255)
    return [v, v, v]
  }
  return [...s.rgb] as [number, number, number]
}

// What a stroke was set to, for the stroke log saved with the picture (WP-23). Sizes in centimetres.
export function strokeRecordOf(s: PaintSettings): StrokeRecord {
  return {
    mode: s.mode === 'erase' ? 'erase' : s.mode === 'smudge' ? 'smudge' : s.mode === 'fill' ? 'fill' : 'paint',
    target: s.target,
    rgb: targetRgb(s),
    size_cm: Math.round(s.radius * 1000) / 10,
    edge: Math.round(s.hardness * 100) / 100,
    strength: Math.round(s.strength * 100) / 100,
    only_clicked_part: s.faceOnly,
    mirror: s.mirror,
  }
}

// 1 mm: a face from the clean-up step has about 400 texels across, so a 1 mm brush still covers several texels there.
export const BRUSH_MIN = 0.001
export const BRUSH_MAX = 0.2
const NEW_PICTURE = 512

export type PaintWarning = { text: string; blocks: boolean }

type Spot = { point: THREE.Vector3; normal: THREE.Vector3; mesh: THREE.Mesh; face: number }
type ToolHooks = {
  picked: (rgb: [number, number, number]) => void
  changed: () => void
  renderer: () => THREE.WebGLRenderer | undefined
  notice: (text: string) => void
}

const _v = new THREE.Vector3()
const _w = new THREE.Vector3()
const _inv = new THREE.Matrix4()
const _ea = new THREE.Vector3()
const _eb = new THREE.Vector3()
const _ec = new THREE.Vector3()

function firstMaterial(m: THREE.Material | THREE.Material[] | undefined | null): THREE.MeshStandardMaterial | null {
  const one = Array.isArray(m) ? m[0] : m
  return one && 'map' in one ? (one as THREE.MeshStandardMaterial) : null
}

// The picture's sRGB bytes. A DataTexture already holds them; a loaded image is drawn onto a canvas. Rows are put in
// glTF order (row 0 at the top, v = 0), so the buffer lines up with a texture that is not flipped.
export function readPicture(texture: THREE.Texture): { width: number; height: number; pixels: Uint8Array } {
  const img = texture.image as { width: number; height: number; data?: ArrayLike<number> }
  const w = img.width
  const h = img.height
  let pixels: Uint8Array
  if (img.data) {
    pixels = Uint8Array.from(img.data as ArrayLike<number>)
    if (texture.flipY) pixels = flipRows(pixels, w, h)
  } else {
    const canvas = document.createElement('canvas')
    canvas.width = w
    canvas.height = h
    const ctx = canvas.getContext('2d', { willReadFrequently: true })
    if (!ctx) throw new Error('no 2D canvas for the picture')
    if (texture.flipY) {
      ctx.translate(0, h)
      ctx.scale(1, -1)
    }
    ctx.drawImage(texture.image as CanvasImageSource, 0, 0, w, h)
    pixels = new Uint8Array(ctx.getImageData(0, 0, w, h).data.buffer)
  }
  return { width: w, height: h, pixels }
}

function flipRows(px: Uint8Array, w: number, h: number): Uint8Array {
  const out = new Uint8Array(px.length)
  const row = w * 4
  for (let y = 0; y < h; y++) out.set(px.subarray(y * row, (y + 1) * row), (h - 1 - y) * row)
  return out
}

// One channel of a metallic-roughness picture (1 = green, roughness; 2 = blue, metal) as a grey picture of its own.
function channelLayer(texture: THREE.Texture, channel: 1 | 2): PaintLayer {
  const pic = readPicture(texture)
  const px = new Uint8Array(pic.pixels.length)
  for (let o = 0; o < px.length; o += 4) {
    const v = pic.pixels[o + channel]
    px[o] = v
    px[o + 1] = v
    px[o + 2] = v
    px[o + 3] = 255
  }
  const layer = new PaintLayer(pic.width, pic.height, px, true)
  layer.texture.wrapS = texture.wrapS
  layer.texture.wrapT = texture.wrapT
  return layer
}

// Whether the model has a shine picture and a metal picture the editor can paint (on the first UV layout), and whether
// it has a colour picture to light (glow is painted on any model the editor can paint).
export function paintableMaps(model: ViewerModel): { shine: boolean; metal: boolean; glow: boolean } {
  let shine = false
  let metal = false
  let glow = false
  for (const mesh of model.meshes) {
    const uv = mesh.geometry?.attributes.uv
    const mat = firstMaterial(model.texturedMaterial(mesh))
    if (!uv || !mat) continue
    if (!mat.map || (mat.map.channel ?? 0) === 0) glow = true
    if (mat.roughnessMap && (mat.roughnessMap.channel ?? 0) === 0) shine = true
    if (mat.metalnessMap && (mat.metalnessMap.channel ?? 0) === 0) metal = true
  }
  return { shine, metal, glow }
}

// Whether a save can carry the paint for this model, known before painting starts and without changing the model: the
// same count PaintSession makes (see saveableMaps): one colour picture, and at most one shine and one metal picture.
export function modelSaveable(model: ViewerModel): boolean {
  const colour = new Set<unknown>()
  const shine = new Set<unknown>()
  const metal = new Set<unknown>()
  for (const mesh of model.meshes) {
    const uv = mesh.geometry?.attributes.uv
    const mat = firstMaterial(model.texturedMaterial(mesh))
    if (!uv || !mat) continue
    if (mat.map && (mat.map.channel ?? 0) !== 0) continue
    colour.add(mat.map ?? mesh)
    if (mat.roughnessMap && (mat.roughnessMap.channel ?? 0) === 0) shine.add(mat.roughnessMap.uuid)
    if (mat.metalnessMap && (mat.metalnessMap.channel ?? 0) === 0) metal.add(mat.metalnessMap.uuid)
  }
  return colour.size === 1 && shine.size <= 1 && metal.size <= 1
}

// Checks that need no change to the model: the warnings the panel shows before painting starts.
export function checkPaint(model: ViewerModel, look: string | null): PaintWarning[] {
  const out: PaintWarning[] = []
  let paintable = 0
  let secondSet = false
  let posUv = 0
  let negUv = 0
  for (const mesh of model.meshes) {
    const uv = mesh.geometry?.attributes.uv as THREE.BufferAttribute | undefined
    const mat = firstMaterial(model.texturedMaterial(mesh))
    if (!uv || !mat) continue
    if (mat.map && (mat.map.channel ?? 0) !== 0) {
      secondSet = true
      continue
    }
    paintable++
    const idx = mesh.geometry.index
    const count = idx ? idx.count : uv.count
    for (let f = 0; f < count / 3; f++) {
      const a = idx ? idx.getX(f * 3) : f * 3
      const b = idx ? idx.getX(f * 3 + 1) : f * 3 + 1
      const c = idx ? idx.getX(f * 3 + 2) : f * 3 + 2
      const area = (uv.getX(b) - uv.getX(a)) * (uv.getY(c) - uv.getY(a)) - (uv.getX(c) - uv.getX(a)) * (uv.getY(b) - uv.getY(a))
      if (area > 0) posUv += area
      else if (area < 0) negUv -= area
    }
  }
  if (paintable === 0) out.push({ text: 'This model has no picture layout to paint on, so painting is off.', blocks: true })
  if (secondSet) out.push({ text: 'Some parts use a second picture layout. Those parts cannot be painted.', blocks: false })
  const total = posUv + negUv
  if (total > 0 && Math.min(posUv, negUv) / total > 0.005) {
    out.push({ text: 'Some parts share the picture mirrored (the left and right sides use one area). A stroke on one side can also show on the other side.', blocks: false })
  }
  if (look === 'lowpoly_flat') {
    out.push({ text: 'The Low-poly look gives every triangle one colour. Painting would break that look, so painting is off for this version.', blocks: true })
  }
  if (look === 'retro64') {
    out.push({ text: 'The Retro 64 look uses a small picture with a few colours. Painted colours are not limited to those colours.', blocks: false })
  }
  return out
}

// The last layer in the list that satisfies the test, or null.
function lastWith(list: PaintLayer[], ok: (l: PaintLayer) => boolean): PaintLayer | null {
  for (let i = list.length - 1; i >= 0; i--) if (ok(list[i])) return list[i]
  return null
}

// The layers a save sends: the one colour picture, and the shine and metal pictures when the model has them.
export type SaveMaps = { colour: PaintLayer; shine: PaintLayer | null; metal: PaintLayer | null; glow: PaintLayer | null }

// The picture layers of one model: a blank picture for each textured part that has none, the model's own picture
// otherwise. Creating a session changes the materials of the model (it gives blank parts a picture, and swaps the
// metallic-roughness picture for its two channels).
export class PaintSession {
  readonly layers: PaintLayer[] = []
  private readonly colourLayers: PaintLayer[] = []
  private readonly shineLayers: PaintLayer[] = []
  private readonly metalLayers: PaintLayer[] = []
  private readonly glowLayers: PaintLayer[] = []
  private readonly colourByMesh = new Map<THREE.Mesh, PaintLayer>()
  private readonly shineByMesh = new Map<THREE.Mesh, PaintLayer>()
  private readonly metalByMesh = new Map<THREE.Mesh, PaintLayer>()
  private readonly glowByMesh = new Map<THREE.Mesh, PaintLayer>()
  // What the model shows as glow while painting: the parent's glow with the brush's edits laid over it (see composeGlow).
  private readonly glowShows: { layer: PaintLayer; colour: PaintLayer; parent: Uint8Array | null; texture: THREE.DataTexture }[] = []
  private readonly targets = new Map<PaintLayer, DabTarget[]>()
  private readonly mirrorX: number
  // The order of the steps across the pictures (WP-32): one entry per step, naming the picture it changed. Undo and redo
  // follow this order, so the step on the button is always the last thing done, whichever picture it was on.
  private undoOrder: PaintLayer[] = []
  private redoOrder: PaintLayer[] = []

  constructor(model: ViewerModel) {
    const layerOf = new Map<THREE.Texture, PaintLayer>()
    const channelOf = new Map<string, PaintLayer>()
    const glowOf = new Map<PaintLayer, PaintLayer>()
    const add = (list: PaintLayer[], byMesh: Map<THREE.Mesh, PaintLayer>, layer: PaintLayer, mesh: THREE.Mesh) => {
      if (!this.layers.includes(layer)) this.layers.push(layer)
      if (!list.includes(layer)) list.push(layer)
      byMesh.set(mesh, layer)
      const target: DabTarget = { mesh, bvh: model.picker.bvhFor(mesh.geometry) }
      const targets = this.targets.get(layer) ?? []
      targets.push(target)
      this.targets.set(layer, targets)
    }
    for (const mesh of model.meshes) {
      const uv = mesh.geometry?.attributes.uv
      const mat = firstMaterial(model.texturedMaterial(mesh))
      if (!uv || !mat) continue
      if (mat.map && (mat.map.channel ?? 0) !== 0) continue
      let layer: PaintLayer | undefined
      if (mat.map) {
        layer = layerOf.get(mat.map)
        if (!layer) {
          // The painted picture replaces the model's texture on the material, with the same wrap settings.
          const original = mat.map
          const pic = readPicture(original)
          layer = new PaintLayer(pic.width, pic.height, pic.pixels)
          layer.texture.wrapS = original.wrapS
          layer.texture.wrapT = original.wrapT
          mat.map = layer.texture
          mat.needsUpdate = true
          layerOf.set(original, layer)
          layerOf.set(layer.texture, layer)
        }
        if (mat.map !== layer.texture) {
          mat.map = layer.texture
          mat.needsUpdate = true
        }
      } else {
        const rgb = { r: 1, g: 1, b: 1 }
        mat.color.getRGB(rgb, THREE.SRGBColorSpace)
        layer = PaintLayer.blank(NEW_PICTURE, NEW_PICTURE, [Math.round(rgb.r * 255), Math.round(rgb.g * 255), Math.round(rgb.b * 255)])
        mat.map = layer.texture
        mat.needsUpdate = true
        layerOf.set(layer.texture, layer)
      }
      add(this.colourLayers, this.colourByMesh, layer, mesh)
      // The glow picture: empty, the size of the colour picture it lights, on the same layout.
      let glow = glowOf.get(layer)
      if (!glow) {
        // Opaque (alpha 255), so the picture keeps its values when it is encoded as a PNG for the save.
        const empty = new Uint8Array(layer.width * layer.height * 4)
        for (let i = 3; i < empty.length; i += 4) empty[i] = 255
        glow = new PaintLayer(layer.width, layer.height, empty, true)
        glowOf.set(layer, glow)
      }
      add(this.glowLayers, this.glowByMesh, glow, mesh)
      this.showGlow(mat, glow, layer)
      // Shine (green channel) and metal (blue channel) of the metallic-roughness picture (WP-32).
      if (mat.roughnessMap && (mat.roughnessMap.channel ?? 0) === 0) {
        const key = `${mat.roughnessMap.uuid}:1`
        let shine = channelOf.get(key)
        if (!shine) {
          shine = channelLayer(mat.roughnessMap, 1)
          channelOf.set(key, shine)
        }
        mat.roughnessMap = shine.texture
        mat.needsUpdate = true
        add(this.shineLayers, this.shineByMesh, shine, mesh)
      }
      if (mat.metalnessMap && (mat.metalnessMap.channel ?? 0) === 0) {
        const key = `${mat.metalnessMap.uuid}:2`
        let metal = channelOf.get(key)
        if (!metal) {
          metal = channelLayer(mat.metalnessMap, 2)
          channelOf.set(key, metal)
        }
        mat.metalnessMap = metal.texture
        mat.needsUpdate = true
        add(this.metalLayers, this.metalByMesh, metal, mesh)
      }
    }
    let minX = Infinity
    let maxX = -Infinity
    for (const mesh of model.meshes) {
      mesh.updateWorldMatrix(true, false)
      const box = new THREE.Box3().setFromObject(mesh)
      if (!box.isEmpty()) {
        minX = Math.min(minX, box.min.x)
        maxX = Math.max(maxX, box.max.x)
      }
    }
    this.mirrorX = Number.isFinite(minX) ? (minX + maxX) / 2 : 0
  }

  // Puts a live glow picture on the material: it starts as the glow the model already shows (the parent's), and refreshGlow
  // keeps it in step with the brush. One per glow layer; parts sharing a colour picture share it.
  private showGlow(mat: THREE.MeshStandardMaterial, glow: PaintLayer, colour: PaintLayer): void {
    let show = this.glowShows.find((g) => g.layer === glow)
    if (!show) {
      let parent: Uint8Array | null = null
      if (mat.emissiveMap) {
        try {
          const pic = readPicture(mat.emissiveMap)
          if (pic.width === glow.width && pic.height === glow.height) parent = pic.pixels
        } catch {
          parent = null
        }
      }
      const texture = new THREE.DataTexture(new Uint8Array(glow.width * glow.height * 4), glow.width, glow.height, THREE.RGBAFormat)
      texture.colorSpace = THREE.SRGBColorSpace
      texture.flipY = false
      texture.generateMipmaps = true
      texture.minFilter = THREE.LinearMipmapLinearFilter
      texture.magFilter = THREE.LinearFilter
      texture.wrapS = mat.map?.wrapS ?? THREE.RepeatWrapping
      texture.wrapT = mat.map?.wrapT ?? THREE.RepeatWrapping
      show = { layer: glow, colour, parent, texture }
      this.glowShows.push(show)
      composeGlow(texture.image.data as unknown as Uint8Array, parent, glow.pixels, colour.pixels, colour.original)
      texture.needsUpdate = true
    }
    mat.emissiveMap = show.texture
    mat.emissive.set(0xffffff)
    mat.emissiveIntensity = 1
    mat.needsUpdate = true
  }

  // Brings the glow shown on the model up to date with the glow picture (after a stroke, an undo, a redo or a reset).
  refreshGlow(only?: PaintLayer): void {
    for (const g of this.glowShows) {
      if (only && g.layer !== only) continue
      composeGlow(g.texture.image.data as unknown as Uint8Array, g.parent, g.layer.pixels, g.colour.pixels, g.colour.original)
      g.texture.needsUpdate = true
    }
  }

  get canUndo(): boolean {
    return this.layers.some((l) => l.canUndo)
  }
  get canRedo(): boolean {
    return this.layers.some((l) => l.canRedo)
  }
  get undoCount(): number {
    return this.layers.reduce((n, l) => n + l.undoCount, 0)
  }
  // The step names for the next undo and the next redo, or null.
  get undoLabel(): string | null {
    return lastWith(this.undoOrder, (l) => l.canUndo)?.undoLabel ?? null
  }
  get redoLabel(): string | null {
    return lastWith(this.redoOrder, (l) => l.canRedo)?.redoLabel ?? null
  }
  // Changes with every new step, undo or redo; equal to the mark taken when the picture was saved means nothing is unsaved.
  get editMark(): string {
    return this.layers.map((l) => l.editMark).join("|")
  }
  get undoBytes(): number {
    return this.layers.reduce((n, l) => n + l.undoBytesUsed, 0)
  }

  // The pictures a save can send: the model's one colour picture, with its shine and metal pictures when it has them.
  // Null when the model has parts with colour pictures of their own (or several shine or metal pictures); those cannot be saved yet.
  saveableMaps(): SaveMaps | null {
    if (this.colourLayers.length !== 1 || this.shineLayers.length > 1 || this.metalLayers.length > 1) return null
    return { colour: this.colourLayers[0], shine: this.shineLayers[0] ?? null, metal: this.metalLayers[0] ?? null, glow: this.glowLayers[0] ?? null }
  }

  // The colour picture a save sends, when the model is saveable (see saveableMaps).
  saveableLayer(): PaintLayer | null {
    return this.saveableMaps()?.colour ?? null
  }

  undo(renderer?: THREE.WebGLRenderer): boolean {
    const layer = lastWith(this.undoOrder, (l) => l.canUndo)
    if (!layer) return false
    this.undoOrder.splice(this.undoOrder.lastIndexOf(layer), 1)
    layer.undo()
    layer.upload(renderer)
    this.refreshGlow()
    this.redoOrder.push(layer)
    return true
  }

  redo(renderer?: THREE.WebGLRenderer): boolean {
    const layer = lastWith(this.redoOrder, (l) => l.canRedo)
    if (!layer) return false
    this.redoOrder.splice(this.redoOrder.lastIndexOf(layer), 1)
    layer.redo()
    layer.upload(renderer)
    this.refreshGlow()
    this.undoOrder.push(layer)
    return true
  }

  // Records a new step on a picture: it is undone before any earlier step, and a new step clears the redo steps.
  private noteStep(layer: PaintLayer): void {
    this.undoOrder.push(layer)
    this.redoOrder = []
  }

  // Sets every picture back to the model's own. Undoable.
  resetAll(renderer?: THREE.WebGLRenderer): void {
    for (const layer of this.layers) {
      const before = layer.undoCount
      layer.resetToOriginal()
      if (layer.undoCount > before) this.noteStep(layer)
      layer.upload(renderer)
    }
    this.refreshGlow()
  }

  // The average colour of the picture around a spot (a 5 by 5 block), as sRGB bytes.
  sampleColour(hit: SurfaceHit): [number, number, number] | null {
    const layer = this.colourByMesh.get(hit.mesh)
    if (!layer || !hit.uv) return null
    const cx = Math.floor(hit.uv.x * layer.width)
    const cy = Math.floor(hit.uv.y * layer.height)
    let r = 0
    let g = 0
    let b = 0
    let n = 0
    for (let dy = -2; dy <= 2; dy++) {
      for (let dx = -2; dx <= 2; dx++) {
        const x = ((cx + dx) % layer.width + layer.width) % layer.width
        const y = ((cy + dy) % layer.height + layer.height) % layer.height
        const o = (y * layer.width + x) * 4
        r += layer.pixels[o]
        g += layer.pixels[o + 1]
        b += layer.pixels[o + 2]
        n++
      }
    }
    return [Math.round(r / n), Math.round(g / n), Math.round(b / n)]
  }

  // The viewer tool for this session. Keep one tool object per session; read the settings through getSettings.
  tool(getSettings: () => PaintSettings, hooks: ToolHooks): ViewerTool {
    let active: PaintLayer | null = null
    let last: THREE.Vector3 | null = null
    // Clicked-face-only: the triangle the stroke began on (and its mirror image, for a mirrored stroke).
    let strokeFace: { mesh: THREE.Mesh; face: number } | null = null
    // Smudge: the colour the stroke is carrying (null until its first dab).
    const carry: { rgb: [number, number, number] | null } = { rgb: null }
    // Circle and Rectangle: the viewer's view, and the drag in progress (client pixels) with its preview.
    let view: ToolView | null = null
    let drawing: { kind: ShapeKind; a: Pt; b: Pt; square: boolean; settings: PaintSettings } | null = null
    let preview: SVGSVGElement | null = null
    const brushOf = (s: PaintSettings): Brush => ({ rgb: targetRgb(s), radius: s.radius, hardness: s.hardness, strength: s.strength, erase: s.mode === 'erase' && s.target !== 'glow' })
    const mapOf = (target: PaintTarget): Map<THREE.Mesh, PaintLayer> => (target === 'shine' ? this.shineByMesh : target === 'metal' ? this.metalByMesh : target === 'glow' ? this.glowByMesh : this.colourByMesh)
    // One dab at a spot. With faceOnly, only the stroke's triangle is painted (faceSpot), and its mirror image for the mirror side.
    const paintAt = (layer: PaintLayer, spot: Spot, s: PaintSettings, faceSpot: { mesh: THREE.Mesh; face: number } | null) => {
      const targets = this.targets.get(layer) ?? []
      const dab: Dab = {
        point: spot.point,
        normal: spot.normal,
        hitMesh: faceSpot?.mesh ?? spot.mesh,
        face: faceSpot?.face ?? spot.face,
        faceOnly: faceSpot !== null,
      }
      const dabOnce = (d: Dab) => (s.mode === 'smudge' ? smudgeDab(layer, targets, d, brushOf(s), carry) : paintDab(layer, targets, d, brushOf(s)))
      dabOnce(dab)
      if (s.mirror) {
        const mirror = this.mirrored(spot, layer)
        if (mirror && mirror.point.distanceTo(spot.point) > s.radius * 0.5) {
          const mirrorFace = faceSpot ? { mesh: mirror.mesh, face: mirror.face } : null
          dabOnce({ ...dab, point: mirror.point, normal: mirror.normal, hitMesh: mirror.mesh, face: mirror.face, faceOnly: mirrorFace !== null })
        }
      }
    }
    const beginStroke = (hit: SurfaceHit, s: PaintSettings): PaintLayer | null => {
      if (active) return active
      const layer = mapOf(s.target).get(hit.mesh) ?? null
      if (!layer) {
        hooks.notice(s.target === 'colour' ? 'That part has no picture to paint on.' : `That part has no ${s.target} picture to paint on.`)
        return null
      }
      layer.beginStroke(strokeRecordOf(s))
      active = layer
      strokeFace = { mesh: hit.mesh, face: hit.face }
      carry.rgb = null
      return layer
    }
    const flush = () => {
      if (active) {
        active.upload(hooks.renderer())
        this.refreshGlow(active)
      }
    }
    const finish = () => {
      if (!active) return
      const layer = active
      active = null
      last = null
      strokeFace = null
      if (layer.endStroke()) {
        this.refreshGlow()
        this.noteStep(layer)
        hooks.changed()
      }
    }
    // Circle or Rectangle: the box from the drag start to the pointer, drawn as a preview.
    const shapeCentre = (d: { a: Pt; b: Pt; square: boolean }): Pt => ({ x: (d.a.x + d.b.x) / 2, y: (d.a.y + d.b.y) / 2 })
    const updatePreview = () => {
      const d = drawing
      if (!d || !view) return
      const box = shapeBox(d.a, d.b, d.square)
      const origin = view.host.getBoundingClientRect()
      const c = shapeCentre(d)
      const r = d.settings.radius * view.pixelsPerMetre(view.pickAt(c.x, c.y)?.distance)
      const local = { x0: box.x0 - origin.left, y0: box.y0 - origin.top, x1: box.x1 - origin.left, y1: box.y1 - origin.top }
      const [rr, gg, bb] = targetRgb(d.settings)
      preview = drawShapePreview(view.host, preview, local, d.kind, d.settings.shapeFilled, 2 * r, `rgb(${rr}, ${gg}, ${bb})`)
    }
    const clearPreview = () => {
      removeShapePreview(preview)
      preview = null
    }
    // Releasing a shape: the centres that paint it are picked onto the model and laid down as one stroke, so one undo removes it.
    const commitShape = (end: Pt, square: boolean) => {
      const d = drawing
      drawing = null
      clearPreview()
      if (!d || !view) return
      const s = d.settings
      const box = shapeBox(d.a, { x: end.x, y: end.y }, square)
      if (box.x1 - box.x0 < 2 && box.y1 - box.y0 < 2) return
      const c = { x: (box.x0 + box.x1) / 2, y: (box.y0 + box.y1) / 2 }
      const r = s.radius * view.pixelsPerMetre(view.pickAt(c.x, c.y)?.distance)
      const centres = shapeCentres(d.kind, box, s.shapeFilled, r)
      const hits = centres.map((p) => view!.pickAt(p.x, p.y))
      const first = hits.find((h) => h && mapOf(s.target).get(h.mesh)) ?? null
      if (!first) return
      const layer = beginStroke(first, s)
      if (!layer) return
      for (const hit of hits) if (hit && mapOf(s.target).get(hit.mesh) === layer) paintAt(layer, hit, s, null)
      flush()
      finish()
    }
    return {
      id: 'paint',
      cursor: 'crosshair',
      bind: (v: ToolView) => {
        view = v
      },
      // The ring is the stroke's own radius, so it cannot drift from what the brush paints (brushRing.ts).
      ringRadius: () => brushRingRadius(getSettings()),
      down: (hit, ev) => {
        const s = getSettings()
        if (isShapeMode(s.mode)) {
          if (!view) return
          drawing = { kind: s.mode === 'circle' ? 'circle' : 'rect', a: { x: ev.clientX, y: ev.clientY }, b: { x: ev.clientX, y: ev.clientY }, square: ev.shiftKey, settings: { ...s } }
          updatePreview()
          return
        }
        if (!hit) return
        if (s.mode === 'pick') {
          if (s.target !== 'colour') {
            hooks.notice('The eyedropper takes colours from the colour picture. Set What to paint to Colour first.')
            return
          }
          const rgb = this.sampleColour(hit)
          if (rgb) hooks.picked(rgb)
          return
        }
        if (s.mode === 'fill') {
          // One click is one fill and one undo step. The seed is the colour under the click.
          const layer = beginStroke(hit, s)
          if (!layer) return
          const seed = this.colourAt(layer, hit)
          if (seed) fillRegion(layer, { mesh: hit.mesh, face: hit.face, rgb: seed }, { rgb: targetRgb(s), tolerance: s.match, strength: s.strength })
          flush()
          finish()
          return
        }
        const layer = beginStroke(hit, s)
        if (!layer) return
        last = hit.point.clone()
        paintAt(layer, hit, s, s.faceOnly ? strokeFace : null)
        flush()
      },
      drag: (hit, ev) => {
        if (drawing) {
          drawing.b = { x: ev.clientX, y: ev.clientY }
          drawing.square = ev.shiftKey
          updatePreview()
          return
        }
        if (!active || !hit || !last) return
        const s = getSettings()
        // Dabs every quarter radius along the path, each pulled back onto the surface.
        const step = Math.max(s.radius * 0.25, 0.001)
        const n = Math.max(1, Math.ceil(last.distanceTo(hit.point) / step))
        for (let k = 1; k <= n; k++) {
          const p = _v.copy(last).lerp(hit.point, k / n)
          const spot: Spot | null = k === n ? { point: hit.point.clone(), normal: hit.normal.clone(), mesh: hit.mesh, face: hit.face } : this.nearestSurface(p, active)
          if (spot) paintAt(active, spot, s, s.faceOnly ? strokeFace : null)
        }
        last = hit.point.clone()
        flush()
      },
      up: (_hit, ev) => {
        if (drawing) {
          commitShape({ x: ev.clientX, y: ev.clientY }, ev.shiftKey)
          return
        }
        finish()
      },
      cancel: () => {
        drawing = null
        clearPreview()
        finish()
      },
    }
  }

  // The colour of the one picture texel under a surface hit (sRGB bytes), or null when the hit has no picture position.
  private colourAt(layer: PaintLayer, hit: SurfaceHit): [number, number, number] | null {
    if (!hit.uv) return null
    const x = ((Math.floor(hit.uv.x * layer.width) % layer.width) + layer.width) % layer.width
    const y = ((Math.floor(hit.uv.y * layer.height) % layer.height) + layer.height) % layer.height
    const o = (y * layer.width + x) * 4
    return [layer.pixels[o], layer.pixels[o + 1], layer.pixels[o + 2]]
  }

  // The nearest surface of this layer's parts to a world point.
  private nearestSurface(point: THREE.Vector3, layer: PaintLayer): Spot | null {
    let best: (Spot & { d: number }) | null = null
    for (const t of this.targets.get(layer) ?? []) {
      const m = t.mesh.matrixWorld
      _inv.copy(m).invert()
      const local = _w.copy(point).applyMatrix4(_inv)
      const hit = t.bvh.closestPointToPoint(local)
      if (!hit || hit.faceIndex == null) continue
      const world = hit.point.clone().applyMatrix4(m)
      const d = world.distanceTo(point)
      if (!best || d < best.d) best = { point: world, normal: this.faceNormal(t.mesh, hit.faceIndex), mesh: t.mesh, face: hit.faceIndex, d }
    }
    return best ? { point: best.point, normal: best.normal, mesh: best.mesh, face: best.face } : null
  }

  // The spot the mirror side of a dab lands on (mirrored across the model's middle, left to right).
  private mirrored(spot: Spot, layer: PaintLayer): Spot | null {
    const p = new THREE.Vector3(2 * this.mirrorX - spot.point.x, spot.point.y, spot.point.z)
    return this.nearestSurface(p, layer)
  }

  private faceNormal(mesh: THREE.Mesh, face: number): THREE.Vector3 {
    const geo = mesh.geometry
    const pos = geo.attributes.position as THREE.BufferAttribute
    const idx = geo.index
    const ia = idx ? idx.getX(face * 3) : face * 3
    const ib = idx ? idx.getX(face * 3 + 1) : face * 3 + 1
    const ic = idx ? idx.getX(face * 3 + 2) : face * 3 + 2
    const m = mesh.matrixWorld
    _ea.fromBufferAttribute(pos, ia).applyMatrix4(m)
    _eb.fromBufferAttribute(pos, ib).applyMatrix4(m)
    _ec.fromBufferAttribute(pos, ic).applyMatrix4(m)
    const n = new THREE.Vector3().subVectors(_eb, _ea).cross(_ec.clone().sub(_ea))
    return n.lengthSq() > 0 ? n.normalize() : n
  }
}
