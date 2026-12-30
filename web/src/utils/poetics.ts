import type {
  CharGridCell,
  DynastyFilter,
  RankedCandidate,
  ScoredCandidate,
  ScriptMode,
  TierId,
  WeightsConfig,
} from '../types'

export const DEFAULT_WEIGHTS: WeightsConfig = {
  alpha: 0.45,
  w_t: 0.5,
  w_d: 1.0,
  w_b: 0.08,
  beta_topo: 0.08,
  tier_gammas: {
    T0: 1.0,
    T1: 0.92,
    T2: 0.78,
    T3: 0.65,
  },
}

export interface SearchPreset {
  queryTrad: string
  querySimp: string
  hintTrad: string
  hintSimp: string
}

export const SEARCH_PRESETS: SearchPreset[] = [
  {
    queryTrad: '天馬來出月支窟',
    querySimp: '天马来出月支窟',
    hintTrad: '入聲仄尾 · 求下聯',
    hintSimp: '入声仄尾 · 求下联',
  },
  {
    queryTrad: '中巴之東巴東山',
    querySimp: '中巴之东巴东山',
    hintTrad: '七平雙回環 · 求上聯',
    hintSimp: '七平双回环 · 求上联',
  },
  {
    queryTrad: '鳥鳴山更幽',
    querySimp: '鸟鸣山更幽',
    hintTrad: '五言平尾 · 求上聯',
    hintSimp: '五言平尾 · 求上联',
  },
  {
    queryTrad: '山光悅鳥性',
    querySimp: '山光悦鸟性',
    hintTrad: '五言工對 · 求下聯',
    hintSimp: '五言工对 · 求下联',
  },
  {
    queryTrad: '無邊落木蕭蕭下',
    querySimp: '无边落木萧萧下',
    hintTrad: '律詩名句 · 對照原配',
    hintSimp: '律诗名句 · 对照原配',
  },
]

export interface ExplainPreset {
  upTrad: string
  upSimp: string
  downTrad: string
  downSimp: string
  tagTrad: string
  tagSimp: string
}

export const EXPLAIN_PRESETS: ExplainPreset[] = [
  {
    upTrad: '獨有英雄驅虎豹',
    upSimp: '独有英雄驱虎豹',
    downTrad: '更無豪傑怕熊羆',
    downSimp: '更无豪杰怕熊罴',
    tagTrad: '全句合掌（雙否定）',
    tagSimp: '全句合掌（双否定）',
  },
  {
    upTrad: '身無彩鳳雙飛翼',
    upSimp: '身无彩凤双飞翼',
    downTrad: '心有靈犀一點通',
    downSimp: '心有灵犀一点通',
    tagTrad: '反對名聯',
    tagSimp: '反对名联',
  },
  {
    upTrad: '蟬噪林逾靜',
    upSimp: '蝉噪林逾静',
    downTrad: '鳥鳴山更幽',
    downSimp: '鸟鸣山更幽',
    tagTrad: '疑似合掌（只標不殺）',
    tagSimp: '疑似合掌（只标不杀）',
  },
  {
    upTrad: '三星白蘭地',
    upSimp: '三星白兰地',
    downTrad: '五月黃梅天',
    downSimp: '五月黄梅天',
    tagTrad: '無情對',
    tagSimp: '无情对',
  },
  {
    upTrad: '即從巴峽穿巫峽',
    upSimp: '即从巴峡穿巫峡',
    downTrad: '便下襄陽向洛陽',
    downSimp: '便下襄阳向洛阳',
    tagTrad: '流水對 · 句內回環',
    tagSimp: '流水对 · 句内回环',
  },
]

export function uiText(trad: string, simp: string, script: ScriptMode): string {
  return script === 'trad' ? trad : simp
}

const TAG_TO_TRAD: Record<string, string> = {
  工对: '工對',
  宽对: '寬對',
  借对: '借對',
  流水对: '流水對',
  反对: '反對',
  无情对: '無情對',
  全句合掌: '全句合掌',
  局部意重: '局部意重',
  疑似合掌: '疑似合掌',
  联间同位重字: '同位重字',
  聯間同位重字: '同位重字',
  同位重字: '同位重字',
  联间异位重字: '異位重字',
  聯間異位重字: '異位重字',
  异位重字: '異位重字',
  異位重字: '異位重字',
  偏枯: '偏枯',
  虚字: '虛字豁免',
  虛字: '虛字豁免',
}

const TAG_TO_SIMP: Record<string, string> = {
  工對: '工对',
  工对: '工对',
  寬對: '宽对',
  宽对: '宽对',
  借對: '借对',
  借对: '借对',
  流水對: '流水对',
  流水对: '流水对',
  反對: '反对',
  反对: '反对',
  無情對: '无情对',
  无情对: '无情对',
  全句合掌: '全句合掌',
  局部意重: '局部意重',
  疑似合掌: '疑似合掌',
  聯間同位重字: '同位重字',
  联间同位重字: '同位重字',
  同位重字: '同位重字',
  聯間異位重字: '异位重字',
  联间异位重字: '异位重字',
  異位重字: '异位重字',
  异位重字: '异位重字',
  偏枯: '偏枯',
  虛字: '虚字豁免',
  虚字: '虚字豁免',
}

export function formatPoeticTag(tag: string, script: ScriptMode): string {
  if (script === 'trad') {
    return TAG_TO_TRAD[tag] ?? tag
  }
  return TAG_TO_SIMP[tag] ?? tag
}

export function formatTierTitle(tier: TierId, script: ScriptMode): string {
  const mapTrad: Record<TierId, string> = {
    T0: 'T0 全律',
    T1: 'T1 寬律',
    T2: 'T2 半律',
    T3: 'T3 唯尾',
  }
  const mapSimp: Record<TierId, string> = {
    T0: 'T0 全律',
    T1: 'T1 宽律',
    T2: 'T2 半律',
    T3: 'T3 唯尾',
  }
  return script === 'trad' ? mapTrad[tier] ?? tier : mapSimp[tier] ?? tier
}

export function formatRelationBadge(cell: CharGridCell, script: ScriptMode): string {
  const raw = cell.relation_tag || ''
  if (!raw) return ''
  if (raw === '虚字' || raw === '虛字') {
    return script === 'trad'
      ? cell.relation_label_trad || '虛字豁免'
      : cell.relation_label_simp || '虚字豁免'
  }
  const fallbackTrad: Record<string, string> = {
    '#': '同類',
    '=': '同義',
    '↔': '反義',
    '⟳': '複字回環',
  }
  const fallbackSimp: Record<string, string> = {
    '#': '同类',
    '=': '同义',
    '↔': '反义',
    '⟳': '复字回环',
  }
  const label =
    script === 'trad'
      ? cell.relation_label_trad || fallbackTrad[raw] || ''
      : cell.relation_label_simp || fallbackSimp[raw] || ''
  return label ? `${raw} ${label}` : raw
}

export function relationBadgeKind(
  tag: string
): 'same-class' | 'synonym' | 'antonym' | 'topo' | 'function' | 'none' {
  if (tag === '#') return 'same-class'
  if (tag === '=') return 'synonym'
  if (tag === '↔') return 'antonym'
  if (tag === '⟳') return 'topo'
  if (tag === '虚字' || tag === '虛字') return 'function'
  return 'none'
}

export function isFullHezhang(c: Pick<ScoredCandidate, 'defects' | 'defects_trad'>): boolean {
  return (
    c.defects.includes('全句合掌') ||
    Boolean(c.defects_trad && c.defects_trad.includes('全句合掌'))
  )
}

export function isSuspectDefect(tag: string): boolean {
  return tag === '疑似合掌'
}

export function normalizeDynastyLabel(dynasty: string, script: ScriptMode): string {
  const d = (dynasty || '').trim()
  if (d === 'tang' || d === 'TANG' || d.startsWith('唐')) return '唐'
  if (d === 'song' || d === 'SONG' || d.startsWith('宋')) return '宋'
  if (!d) return uiText('古詩', '古诗', script)
  return d
}

export function matchesDynastyFilter(dynasty: string, filter: DynastyFilter): boolean {
  if (filter === 'all') return true
  const norm = normalizeDynastyLabel(dynasty, 'trad')
  return norm === filter
}

/**
 * Exact Unicode CJK Unified/Compatibility Ideograph check matching `schemas.py:is_cjk_hanzi`.
 */
export function isCjkHanziCodePoint(cp: number): boolean {
  return (
    (cp >= 0x4e00 && cp <= 0x9fff) ||
    (cp >= 0x3400 && cp <= 0x4dbf) ||
    (cp >= 0x20000 && cp <= 0x2a6df) ||
    (cp >= 0x2a700 && cp <= 0x2b73f) ||
    (cp >= 0x2b740 && cp <= 0x2b81f) ||
    (cp >= 0x2b820 && cp <= 0x2ceaf) ||
    (cp >= 0x2ceb0 && cp <= 0x2ebef) ||
    (cp >= 0x30000 && cp <= 0x3134f) ||
    (cp >= 0x31350 && cp <= 0x323af) ||
    (cp >= 0x2ebf0 && cp <= 0x2ee5f) ||
    (cp >= 0xf900 && cp <= 0xfaff) ||
    (cp >= 0x2f800 && cp <= 0x2fa1f)
  )
}

export interface ValidationResult {
  valid: boolean
  cleaned: string
  charCount: number
  error: string | null
}

export function validateVerseInput(raw: string, script: ScriptMode): ValidationResult {
  const cleaned = raw.trim()
  if (!cleaned) {
    return { valid: false, cleaned: '', charCount: 0, error: null }
  }
  const codePoints = Array.from(cleaned)
  const charCount = codePoints.length
  const bad = codePoints.find((ch) => {
    const cp = ch.codePointAt(0)
    return cp === undefined || !isCjkHanziCodePoint(cp)
  })
  if (bad) {
    return {
      valid: false,
      cleaned,
      charCount,
      error: uiText(
        `僅受理純漢字詩句，請勿包含標點、空格或非漢字字符（發現「${bad}」）`,
        `仅受理纯汉字诗句，请勿包含标点、空格或非汉字字符（发现“${bad}”）`,
        script
      ),
    }
  }
  if (charCount !== 5 && charCount !== 7) {
    return {
      valid: false,
      cleaned,
      charCount,
      error: uiText(
        `僅受理五言（5字）或七言（7字）詩句，當前為 ${charCount} 字`,
        `仅受理五言（5字）或七言（7字）诗句，当前为 ${charCount} 字`,
        script
      ),
    }
  }
  return { valid: true, cleaned, charCount, error: null }
}

export function validateCoupletPairInput(
  upRaw: string,
  downRaw: string,
  script: ScriptMode
): { valid: boolean; up: string; down: string; error: string | null } {
  const upRes = validateVerseInput(upRaw, script)
  const downRes = validateVerseInput(downRaw, script)
  if (!upRes.cleaned || !downRes.cleaned) {
    return {
      valid: false,
      up: upRes.cleaned,
      down: downRes.cleaned,
      error: uiText('請完整輸入上聯與下聯（五言或七言純漢字）', '请完整输入上联与下联（五言或七言纯汉字）', script),
    }
  }
  if (upRes.error) {
    return {
      valid: false,
      up: upRes.cleaned,
      down: downRes.cleaned,
      error: `${uiText('上聯：', '上联：', script)}${upRes.error}`,
    }
  }
  if (downRes.error) {
    return {
      valid: false,
      up: upRes.cleaned,
      down: downRes.cleaned,
      error: `${uiText('下聯：', '下联：', script)}${downRes.error}`,
    }
  }
  if (upRes.charCount !== downRes.charCount) {
    return {
      valid: false,
      up: upRes.cleaned,
      down: downRes.cleaned,
      error: uiText(
        `上下聯字數須相等（上聯 ${upRes.charCount} 字，下聯 ${downRes.charCount} 字）`,
        `上下联字数须相等（上联 ${upRes.charCount} 字，下联 ${downRes.charCount} 字）`,
        script
      ),
    }
  }
  return { valid: true, up: upRes.cleaned, down: downRes.cleaned, error: null }
}

export interface FormulaTerms {
  synTerm: number
  semTerm: number
  topoTerm: number
  sStruct: number
  toneFactor: number
  defectFactor: number
  antiTerm: number
  score: number
}

/**
 * Exact bounded positive composite formula (§2.3 & schemas.py:compute_composite_score):
 *   sStruct = (1 - alpha) * c.s_syn + alpha * c.s_sem + c.topo_bonus
 *   score = sStruct * Math.pow(c.tier_gamma, wt) * Math.max(0.05, 1 - wd * c.delta_sum) + wb * c.bonus_anti
 */
export function computeFormulaTerms(
  c: Pick<
    ScoredCandidate,
    's_syn' | 's_sem' | 'topo_bonus' | 'tier_gamma' | 'delta_sum' | 'bonus_anti'
  >,
  alpha: number,
  wt: number,
  wd: number,
  wb: number
): FormulaTerms {
  const synTerm = (1 - alpha) * c.s_syn
  const semTerm = alpha * c.s_sem
  const topoTerm = c.topo_bonus
  const sStruct = synTerm + semTerm + topoTerm
  const toneFactor = Math.pow(c.tier_gamma, wt)
  const defectFactor = Math.max(0.05, 1 - wd * c.delta_sum)
  const antiTerm = wb * c.bonus_anti
  const score = sStruct * toneFactor * defectFactor + antiTerm
  return {
    synTerm,
    semTerm,
    topoTerm,
    sStruct,
    toneFactor,
    defectFactor,
    antiTerm,
    score,
  }
}

export function rerankCandidatesInMemory(
  candidates: ScoredCandidate[],
  alpha: number,
  wt: number,
  wd: number,
  wb: number
): RankedCandidate[] {
  const len = candidates.length
  const out: RankedCandidate[] = new Array(len)
  for (let i = 0; i < len; i++) {
    const c = candidates[i]
    const sStruct = (1 - alpha) * c.s_syn + alpha * c.s_sem + c.topo_bonus
    const toneFactor = Math.pow(c.tier_gamma, wt)
    const defectFactor = Math.max(0.05, 1 - wd * c.delta_sum)
    const antiTerm = wb * c.bonus_anti
    const score = sStruct * toneFactor * defectFactor + antiTerm
    out[i] = {
      ...c,
      live_score: score,
      live_s_struct: sStruct,
      live_tone_factor: toneFactor,
      live_defect_factor: defectFactor,
      live_anti_term: antiTerm,
    }
  }
  out.sort((a, b) => b.live_score - a.live_score || a.line_id - b.line_id)
  return out
}
