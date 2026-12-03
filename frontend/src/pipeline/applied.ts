// What is said beside Apply once the new version was asked for (Fine-tune).
import type { VersionStatus } from '../api'

export function appliedLine(number: number, status: VersionStatus): string {
  if (status === 'queued' || status === 'running') return `Applied. Version ${number} is being made.`
  if (status === 'done') return `Done: version ${number} is made.`
  return `Version ${number} did not finish.`
}
