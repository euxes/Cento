import type { BasketItem, ScoredCandidate, ScriptMode } from '../types'
import {
  formatPoeticTag,
  formatScorePoints,
  formatTierLabel,
  normalizeDynastyLabel,
  uiText,
} from './poetics'

const BASKET_STORAGE_KEY = 'cento_basket_v1'

export function loadBasketFromStorage(): BasketItem[] {
  try {
    const raw = localStorage.getItem(BASKET_STORAGE_KEY)
    if (!raw) return []
    const parsed = JSON.parse(raw) as unknown
    if (!Array.isArray(parsed)) return []
    return parsed.filter(
      (item): item is BasketItem =>
        Boolean(item) &&
        typeof item === 'object' &&
        typeof (item as BasketItem).id === 'string' &&
        typeof (item as BasketItem).upTrad === 'string' &&
        typeof (item as BasketItem).downTrad === 'string'
    )
  } catch {
    return []
  }
}

export function saveBasketToStorage(items: BasketItem[]): void {
  try {
    localStorage.setItem(BASKET_STORAGE_KEY, JSON.stringify(items))
  } catch {
    // Ignore storage quota errors cleanly
  }
}

export function buildBasketId(upTrad: string, downTrad: string): string {
  return `${upTrad}__${downTrad}`
}

export function createBasketItemFromCandidate(
  c: ScoredCandidate,
  liveScore: number,
  sourceMode: 'search' | 'explain'
): BasketItem {
  const upTrad = c.up_text_trad || (c.candidate_role === 'up' ? c.text_trad : '')
  const upSimp = c.up_text_simp || (c.candidate_role === 'up' ? c.text_simp : upTrad)
  const downTrad = c.down_text_trad || (c.candidate_role === 'down' ? c.text_trad : '')
  const downSimp = c.down_text_simp || (c.candidate_role === 'down' ? c.text_simp : downTrad)

  return {
    id: buildBasketId(upTrad, downTrad),
    savedAt: new Date().toISOString(),
    sourceMode,
    lineId: c.line_id >= 0 ? c.line_id : null,
    upTrad,
    upSimp,
    downTrad,
    downSimp,
    queryRole: c.candidate_role,
    dynasty: c.dynasty || '',
    authorTrad: c.author || '',
    authorSimp: c.author_simp || c.author || '',
    titleTrad: c.title || '',
    titleSimp: c.title_simp || c.title || '',
    tier: c.tier,
    score: Number(liveScore.toFixed(4)),
    styles: [...c.styles],
    defects: [...c.defects],
    isSamePoem: c.is_same_poem,
    note: '',
  }
}

export function formatSingleCoupletCopy(item: BasketItem, script: ScriptMode): string {
  const up = script === 'trad' ? item.upTrad : item.upSimp
  const down = script === 'trad' ? item.downTrad : item.downSimp
  const author = script === 'trad' ? item.authorTrad : item.authorSimp
  const title = script === 'trad' ? item.titleTrad : item.titleSimp
  const dyn = item.dynasty ? `[${normalizeDynastyLabel(item.dynasty, script)}] ` : ''
  const cite = author ? ` —— ${dyn}${author}${title ? `《${title}》` : ''}` : ''
  const note = item.note.trim() ? `\n${uiText('題記：', '题记：', script)}${item.note.trim()}` : ''
  return `${up}，${down}。${cite}${note}`
}

export function formatBasketMarkdown(items: BasketItem[], script: ScriptMode): string {
  const title = uiText('# 集句詩箋 · Cento 收藏集', '# 集句诗笺 · Cento 收藏集', script)
  const lines: string[] = [title, '']

  items.forEach((item, idx) => {
    const up = script === 'trad' ? item.upTrad : item.upSimp
    const down = script === 'trad' ? item.downTrad : item.downSimp
    const author = script === 'trad' ? item.authorTrad : item.authorSimp
    const poemTitle = script === 'trad' ? item.titleTrad : item.titleSimp
    const dyn = item.dynasty ? `[${normalizeDynastyLabel(item.dynasty, script)}] ` : ''
    const tags = [
      formatTierLabel(item.tier, script),
      ...item.styles.map((s) => formatPoeticTag(s, script)),
      ...item.defects.map((d) => formatPoeticTag(d, script)),
    ].join(' · ')

    lines.push(`## ${idx + 1}. ${up} ／ ${down}`)
    if (author || poemTitle) {
      lines.push(`- **${uiText('配句出處', '配句出处', script)}**：${dyn}${author}${poemTitle ? `《${poemTitle}》` : ''}`)
    }
    lines.push(
      `- **${uiText('格律評定', '格律评定', script)}**：${tags}（${uiText('契合度', '契合度', script)} ${formatScorePoints(item.score)} ${uiText('分', '分', script)}）`
    )
    if (item.note.trim()) {
      lines.push(`- **${uiText('創作題記', '创作题记', script)}**：${item.note.trim()}`)
    }
    lines.push('')
  })

  return lines.join('\n')
}

export function formatBasketTxt(items: BasketItem[], script: ScriptMode): string {
  const header = uiText('=== 集句詩箋 · Cento ===', '=== 集句诗笺 · Cento ===', script)
  const blocks = items.map((item, idx) => {
    return `${idx + 1}. ${formatSingleCoupletCopy(item, script)}`
  })
  return [header, '', ...blocks, ''].join('\n')
}

export function formatBasketJson(items: BasketItem[]): string {
  return JSON.stringify(
    {
      exportedAt: new Date().toISOString(),
      count: items.length,
      items,
    },
    null,
    2
  )
}

export function downloadTextFile(filename: string, content: string, mimeType: string): void {
  const blob = new Blob([content], { type: `${mimeType};charset=utf-8` })
  const url = URL.createObjectURL(blob)
  const anchor = document.createElement('a')
  anchor.href = url
  anchor.download = filename
  document.body.appendChild(anchor)
  anchor.click()
  document.body.removeChild(anchor)
  setTimeout(() => URL.revokeObjectURL(url), 500)
}
