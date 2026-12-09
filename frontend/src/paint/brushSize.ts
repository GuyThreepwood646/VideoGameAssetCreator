// The brush size slider: positions on the slider are stops, fine where fine work needs them (1 mm apart below 1 cm)
// and coarser above, so one slider reaches from a 1 mm face detail to a 40 cm sweep. Sizes are the brush radius in
// metres on the model, as PaintSettings.radius and ShapeSettings.radius hold them.

// The stops in millimetres: 1 mm apart to 1 cm, 2 mm to 3 cm, 5 mm to 10 cm, 1 cm to 20 cm, 2 cm to 40 cm.
const STOPS_MM: number[] = (() => {
  const out: number[] = []
  const run = (from: number, to: number, step: number) => {
    for (let mm = from; mm <= to; mm += step) out.push(mm)
  }
  run(1, 10, 1)
  run(12, 30, 2)
  run(35, 100, 5)
  run(110, 200, 10)
  run(220, 400, 20)
  return out
})()

// The stops (metres) from min to max, both included.
export function sizeStops(min: number, max: number): number[] {
  return STOPS_MM.map((mm) => mm / 1000).filter((r) => r >= min - 1e-9 && r <= max + 1e-9)
}

// The slider position of the stop nearest to a radius.
export function stopIndex(stops: number[], radius: number): number {
  let best = 0
  for (let i = 1; i < stops.length; i++) if (Math.abs(stops[i] - radius) < Math.abs(stops[best] - radius)) best = i
  return best
}

// A size as people read it: millimetres under 1 cm, centimetres from there ("4 mm", "1 cm", "1.2 cm", "20 cm").
export function sizeText(radius: number): string {
  const mm = Math.round(radius * 1000)
  if (mm < 10) return `${mm} mm`
  const cm = mm / 10
  return `${Number.isInteger(cm) ? cm : cm.toFixed(1)} cm`
}
