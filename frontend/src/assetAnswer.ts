// Which answer about an asset the page may show. A request for an asset can finish after the person has moved to
// another asset, or after a newer request for the same asset has already been applied; such an answer is dropped.
// Used by AssetPage's asset reloads: the page passes the asset it shows now, and each request gets a ticket.

export type Ticket = { seq: number; assetId: string }

export class AnswerGate {
  private issued = 0
  private applied = 0

  // A new request for an asset. Call before the request is sent.
  issue(assetId: string): Ticket {
    this.issued += 1
    return { seq: this.issued, assetId }
  }

  // True when the answer may be shown: it is for the asset on the page and newer than every answer applied so far.
  isCurrent(ticket: Ticket, pageAssetId: string): boolean {
    return ticket.assetId === pageAssetId && ticket.seq > this.applied
  }

  // Checks the answer and, when it is shown, records it so an older answer arriving later is dropped.
  accept(ticket: Ticket, pageAssetId: string): boolean {
    if (!this.isCurrent(ticket, pageAssetId)) return false
    this.applied = ticket.seq
    return true
  }
}
