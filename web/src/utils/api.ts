import type {
  ErrorResponse,
  ExplainResponse,
  FeedbackReason,
  FeedbackSummary,
  FeedbackVerdict,
  HealthzResponse,
  LineDetailResponse,
  ProfileEvent,
  RecallEvent,
  RerankEvent,
  WeightsConfig,
} from '../types'

export class ApiClientError extends Error {
  readonly code: string
  readonly status: number

  constructor(code: string, message: string, status: number) {
    super(message)
    this.name = 'ApiClientError'
    this.code = code
    this.status = status
  }
}

async function parseApiError(res: Response): Promise<ApiClientError> {
  try {
    const body = (await res.json()) as Partial<ErrorResponse>
    if (body && typeof body.message === 'string') {
      return new ApiClientError(body.error || `http_${res.status}`, body.message, res.status)
    }
  } catch {
    // Fall back to text/status when response is non-JSON
  }
  return new ApiClientError(
    `http_${res.status}`,
    `服務請求失敗（HTTP ${res.status} ${res.statusText || ''}）`.trim(),
    res.status
  )
}

export interface SearchStreamCallbacks {
  onProfile: (ev: ProfileEvent) => void
  onRecall: (ev: RecallEvent) => void
  onRerank: (ev: RerankEvent) => void
}

function dispatchSseBlock(rawBlock: string, callbacks: SearchStreamCallbacks): void {
  const trimmed = rawBlock.trim()
  if (!trimmed) return
  let eventName = 'message'
  const dataLines: string[] = []

  for (const rawLine of trimmed.split(/\r?\n/)) {
    if (!rawLine || rawLine.startsWith(':')) continue
    if (rawLine.startsWith('event:')) {
      eventName = rawLine.slice(6).trim()
    } else if (rawLine.startsWith('data:')) {
      dataLines.push(rawLine.slice(5).trimStart())
    }
  }

  if (dataLines.length === 0) return
  const payloadText = dataLines.join('\n')
  const parsed = JSON.parse(payloadText) as unknown

  if (eventName === 'profile') {
    callbacks.onProfile(parsed as ProfileEvent)
  } else if (eventName === 'recall') {
    callbacks.onRecall(parsed as RecallEvent)
  } else if (eventName === 'rerank') {
    callbacks.onRerank(parsed as RerankEvent)
  } else if (eventName === 'error') {
    const errObj = parsed as Partial<ErrorResponse>
    throw new ApiClientError(
      errObj.error || 'stream_error',
      errObj.message || '檢索流發生異常',
      500
    )
  }
}

export async function streamSearch(
  query: string,
  flipRole: boolean,
  callbacks: SearchStreamCallbacks,
  signal: AbortSignal,
  strictTopo: boolean = false
): Promise<void> {
  const res = await fetch('/api/search', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'text/event-stream',
    },
    body: JSON.stringify({ query, flip_role: flipRole, strict_topo: strictTopo }),
    signal,
  })

  if (!res.ok) {
    throw await parseApiError(res)
  }
  if (!res.body) {
    throw new ApiClientError('empty_stream', '瀏覽器未返回可讀 SSE 響應流', 500)
  }

  const reader = res.body.getReader()
  const decoder = new TextDecoder('utf-8')
  let buffer = ''

  try {
    while (true) {
      const { value, done } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })

      let sepMatch = buffer.match(/\r?\n\r?\n/)
      while (sepMatch && sepMatch.index !== undefined) {
        const block = buffer.slice(0, sepMatch.index)
        buffer = buffer.slice(sepMatch.index + sepMatch[0].length)
        dispatchSseBlock(block, callbacks)
        sepMatch = buffer.match(/\r?\n\r?\n/)
      }
    }
    buffer += decoder.decode()
    if (buffer.trim()) {
      dispatchSseBlock(buffer, callbacks)
    }
  } finally {
    reader.releaseLock()
  }
}

export async function fetchExplain(
  up: string,
  down: string,
  signal?: AbortSignal
): Promise<ExplainResponse> {
  const params = new URLSearchParams({ up, down })
  const res = await fetch(`/api/explain?${params.toString()}`, {
    method: 'GET',
    headers: { Accept: 'application/json' },
    signal,
  })
  if (!res.ok) {
    throw await parseApiError(res)
  }
  return (await res.json()) as ExplainResponse
}

const lineDetailCache = new Map<number, LineDetailResponse>()
const MAX_LINE_CACHE = 256

export function getCachedLineDetail(lineId: number): LineDetailResponse | undefined {
  return lineDetailCache.get(lineId)
}

export async function fetchLineDetail(
  lineId: number,
  signal?: AbortSignal
): Promise<LineDetailResponse> {
  const cached = lineDetailCache.get(lineId)
  if (cached) return cached

  const res = await fetch(`/api/line/${encodeURIComponent(String(lineId))}`, {
    method: 'GET',
    headers: { Accept: 'application/json' },
    signal,
  })
  if (!res.ok) {
    throw await parseApiError(res)
  }
  const data = (await res.json()) as LineDetailResponse
  if (lineDetailCache.size >= MAX_LINE_CACHE) {
    const oldestKey = lineDetailCache.keys().next().value
    if (oldestKey !== undefined) {
      lineDetailCache.delete(oldestKey)
    }
  }
  lineDetailCache.set(lineId, data)
  return data
}

export async function fetchWeights(signal?: AbortSignal): Promise<WeightsConfig> {
  const res = await fetch('/api/weights', {
    method: 'GET',
    headers: { Accept: 'application/json' },
    signal,
  })
  if (!res.ok) {
    throw await parseApiError(res)
  }
  return (await res.json()) as WeightsConfig
}

export async function fetchStats(signal?: AbortSignal): Promise<HealthzResponse> {
  const res = await fetch('/api/stats', {
    method: 'GET',
    headers: { Accept: 'application/json' },
    signal,
  })
  if (!res.ok) {
    throw await parseApiError(res)
  }
  return (await res.json()) as HealthzResponse
}

export async function submitFeedback(payload: {
  query: string
  flip_role: boolean
  candidate_line_id: number
  candidate_trad: string
  verdict: FeedbackVerdict
  reason?: FeedbackReason
}): Promise<{ action: string; feedback_summary: FeedbackSummary }> {
  const res = await fetch('/api/feedback', {
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      Accept: 'application/json',
    },
    body: JSON.stringify(payload),
  })
  if (!res.ok) {
    throw await parseApiError(res)
  }
  return (await res.json()) as { action: string; feedback_summary: FeedbackSummary }
}

export async function resetQueryFeedback(
  query: string,
  flipRole: boolean
): Promise<{ deleted: number; feedback_summary: FeedbackSummary }> {
  const params = new URLSearchParams({
    query,
    flip_role: flipRole ? 'true' : 'false',
  })
  const res = await fetch(`/api/feedback?${params.toString()}`, {
    method: 'DELETE',
    headers: { Accept: 'application/json' },
  })
  if (!res.ok) {
    throw await parseApiError(res)
  }
  return (await res.json()) as { deleted: number; feedback_summary: FeedbackSummary }
}
