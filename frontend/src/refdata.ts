// Reference tables (categories, styles, platforms, stages) fetched once and shared.
import { useEffect, useState } from 'react'
import { api, type Category, type CheckTiers, type Platform, type StageInfo, type StylePreset } from './api'
import { rememberCategories, rememberSizeKnob } from './help'

export type RefData = { categories: Category[]; styles: StylePreset[]; platforms: Platform[]; stages: StageInfo[]; checkTiers: CheckTiers | null }

let cached: Promise<RefData> | null = null

export function loadRefData(): Promise<RefData> {
  if (!cached) {
    cached = Promise.all([api.categories(), api.styles(), api.platforms(), api.stages(), api.checkTiers().catch(() => null)]).then(([categories, styles, platforms, stages, checkTiers]) => {
      rememberCategories(categories)
      rememberSizeKnob(stages)
      return { categories, styles, platforms, stages, checkTiers }
    })
    cached.catch(() => {
      cached = null
    })
  }
  return cached
}

const stagesByCategory = new Map<string, Promise<StageInfo[]>>()
function loadStages(category: string): Promise<StageInfo[]> {
  let got = stagesByCategory.get(category)
  if (!got) {
    got = api.stages(category)
    stagesByCategory.set(category, got)
    got.catch(() => stagesByCategory.delete(category))
  }
  return got
}

// With a category, `stages` carries that kind of asset's own time estimates once they have loaded.
export function useRefData(category?: string): { ref: RefData | null; error: unknown } {
  const [ref, setRef] = useState<RefData | null>(null)
  const [error, setError] = useState<unknown>(null)
  useEffect(() => {
    let alive = true
    loadRefData().then(
      (r) => alive && setRef(r),
      (e) => alive && setError(e),
    )
    return () => {
      alive = false
    }
  }, [])
  const [own, setOwn] = useState<{ category: string; stages: StageInfo[] } | null>(null)
  useEffect(() => {
    if (!category) return
    let alive = true
    loadStages(category).then((stages) => alive && setOwn({ category, stages }), () => {})
    return () => {
      alive = false
    }
  }, [category])
  return { ref: ref && own && own.category === category ? { ...ref, stages: own.stages } : ref, error }
}

export function platformLabel(ref: RefData | null, id: string): string {
  return ref?.platforms.find((p) => p.id === id)?.label ?? id
}

// Empty until the categories have loaded, so the raw key ("environment") never shows for a moment before its label.
export function categoryLabel(ref: RefData | null, id: string): string {
  if (!ref) return ''
  return ref.categories.find((c) => c.id === id)?.label ?? id
}

// Category id -> the plain name the app shows for it ("Humanoid", "Rigid prop").
export function useCategoryLabels(): Map<string, string> {
  const { ref } = useRefData()
  return new Map((ref?.categories ?? []).map((c) => [c.id, c.label]))
}

