import type {
  CharGridCell,
  DynastyFilter,
  FeedbackReason,
  RankedCandidate,
  ScoredCandidate,
  ScriptMode,
  SearchHistoryItem,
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
    hintTrad: '雙回環句 · 求上聯',
    hintSimp: '双回环句 · 求上联',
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
    hintTrad: '五言名句 · 求下聯',
    hintSimp: '五言名句 · 求下联',
  },
  {
    queryTrad: '無邊落木蕭蕭下',
    querySimp: '无边落木萧萧下',
    hintTrad: '七律名句 · 可觀原配',
    hintSimp: '七律名句 · 可观原配',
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
    tagTrad: '全句合掌',
    tagSimp: '全句合掌',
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
    tagTrad: '疑似合掌',
    tagSimp: '疑似合掌',
  },
  {
    upTrad: '三星白蘭地',
    upSimp: '三星白兰地',
    downTrad: '五月黃梅天',
    downSimp: '五月黄梅天',
    tagTrad: '無情巧對',
    tagSimp: '无情巧对',
  },
  {
    upTrad: '即從巴峽穿巫峽',
    upSimp: '即从巴峡穿巫峡',
    downTrad: '便下襄陽向洛陽',
    downSimp: '便下襄阳向洛阳',
    tagTrad: '流水回環',
    tagSimp: '流水回环',
  },
]

export function uiText(trad: string, simp: string, script: ScriptMode): string {
  return script === 'trad' ? trad : simp
}

/**
 * Format bounded composite score (0..1.0) onto an intuitive 0..100.0 point scale
 * while internal sorting preserves exact unrounded floats.
 */
export function formatScorePoints(rawScore: number): string {
  if (!Number.isFinite(rawScore) || rawScore <= 0) return '0.0'
  return Math.min(100, Math.max(0, rawScore * 100)).toFixed(1)
}

export const SEARCH_HISTORY_STORAGE_KEY = 'cento_search_history_v1'
export const MAX_SEARCH_HISTORY = 12

export function loadSearchHistoryFromStorage(): SearchHistoryItem[] {
  try {
    const raw = localStorage.getItem(SEARCH_HISTORY_STORAGE_KEY)
    if (!raw) return []
    const parsed = JSON.parse(raw) as unknown
    if (!Array.isArray(parsed)) return []
    const seen = new Set<string>()
    const out: SearchHistoryItem[] = []
    for (const item of parsed) {
      if (
        item &&
        typeof item === 'object' &&
        typeof (item as SearchHistoryItem).raw === 'string' &&
        typeof (item as SearchHistoryItem).normTrad === 'string' &&
        typeof (item as SearchHistoryItem).normSimp === 'string'
      ) {
        const normTrad = (item as SearchHistoryItem).normTrad.trim()
        const normSimp = (item as SearchHistoryItem).normSimp.trim()
        const rawText = (item as SearchHistoryItem).raw.trim()
        if (!normTrad || !normSimp || seen.has(normTrad)) continue
        seen.add(normTrad)
        out.push({ raw: rawText || normTrad, normTrad, normSimp })
        if (out.length >= MAX_SEARCH_HISTORY) break
      }
    }
    return out
  } catch {
    return []
  }
}

export function saveSearchHistoryToStorage(items: SearchHistoryItem[]): void {
  try {
    localStorage.setItem(
      SEARCH_HISTORY_STORAGE_KEY,
      JSON.stringify(items.slice(0, MAX_SEARCH_HISTORY))
    )
  } catch {
    // Ignore storage quota or private-browsing errors cleanly
  }
}

export function upsertSearchHistoryItem(
  list: SearchHistoryItem[],
  entry: SearchHistoryItem
): SearchHistoryItem[] {
  const normTrad = entry.normTrad.trim()
  const normSimp = entry.normSimp.trim()
  const raw = entry.raw.trim() || normTrad
  if (!normTrad || !normSimp) return list
  const filtered = list.filter(
    (it) => it.normTrad !== normTrad && it.normSimp !== normSimp
  )
  return [{ raw, normTrad, normSimp }, ...filtered].slice(0, MAX_SEARCH_HISTORY)
}

const DIGIT_CN: Record<string, string> = {
  '1': '一',
  '2': '二',
  '3': '三',
  '4': '四',
  '5': '五',
  '6': '六',
  '7': '七',
}

export function formatMeterAndRhythm(
  length: number,
  rhythmStr: string,
  script: ScriptMode
): string {
  const meter =
    length === 5
      ? uiText('五言', '五言', script)
      : length === 7
        ? uiText('七言', '七言', script)
        : `${length}${uiText('言', '言', script)}`
  if (!rhythmStr) return meter
  const parts = rhythmStr.split('-').filter(Boolean)
  if (parts.length >= 2 && parts.length <= 4 && parts.every((p) => DIGIT_CN[p])) {
    const cn = parts.map((p) => DIGIT_CN[p]).join('')
    return `${meter} · ${cn}${uiText('句式', '句式', script)}`
  }
  return meter
}

export function compactPosLabel(label: string): string {
  const s = (label || '').trim()
  const map: Record<string, string> = {
    名詞: '名',
    名词: '名',
    專名: '專',
    专名: '专',
    動詞: '動',
    动词: '动',
    形容: '形',
    副詞: '副',
    副词: '副',
    數詞: '數',
    数词: '数',
    代詞: '代',
    代词: '代',
    助動: '助',
    助动: '助',
    介詞: '介',
    介词: '介',
    連詞: '連',
    连词: '连',
    助詞: '虛',
    助词: '虚',
    其他: '語',
  }
  return map[s] || s.slice(0, 1)
}

export function toneCharLabel(tone: string, symbol: string): string {
  if (tone === 'P' || symbol === '○') return '平'
  if (tone === 'Z' || symbol === '●') return '仄'
  return '通'
}

export function describeAlphaSlider(val: number, script: ScriptMode): string {
  const pct = Math.round(val * 100)
  if (val < 0.25) return uiText(`偏寬對 ${pct}%`, `偏宽对 ${pct}%`, script)
  if (val > 0.68) return uiText(`重工對 ${pct}%`, `重工对 ${pct}%`, script)
  return uiText(`工寬均衡 ${pct}%`, `工宽均衡 ${pct}%`, script)
}

export function describeToneSlider(val: number, script: ScriptMode): string {
  if (val <= 0.1) return uiText('不拘平仄', '不拘平仄', script)
  if (val < 0.45) return uiText('古風寬鬆', '古风宽松', script)
  if (val <= 0.85) return uiText('兼顧寬律', '兼顾宽律', script)
  if (val <= 1.35) return uiText('近體合律', '近体合律', script)
  return uiText('嚴守格律', '严守格律', script)
}

export function describeDefectSlider(val: number, script: ScriptMode): string {
  if (val <= 0.2) return uiText('極度寬容', '极度宽容', script)
  if (val < 0.75) return uiText('略作避忌', '略作避忌', script)
  if (val <= 1.25) return uiText('常規避忌', '常规避忌', script)
  return uiText('嚴避重意', '严避重意', script)
}

export function isCleanClassicalVolume(volume: string | null | undefined): boolean {
  if (!volume) return false
  const v = volume.trim()
  if (!v) return false
  // Filter out raw dataset JSON shard filenames like `poet.song.145000` or `poet.tang.9000`
  if (/^poet\./i.test(v) || /\.json$/i.test(v) || /^[a-z0-9_.-]+$/i.test(v)) {
    return false
  }
  return true
}

const LVSUI_CATEGORY_SIMP: Record<string, string> = {
  登覽類: '登览类',
  朝省類: '朝省类',
  懷古類: '怀古类',
  庭宇類: '庭宇类',
  昇平類: '升平类',
  宦情類: '宦情类',
  風懷類: '风怀类',
  宴集類: '宴集类',
  老壽類: '老寿类',
  春日類: '春日类',
  夏日類: '夏日类',
  秋日類: '秋日类',
  冬日類: '冬日类',
  晨朝類: '晨朝类',
  暮夜類: '暮夜类',
  節序類: '节序类',
  晴雨類: '晴雨类',
  雜類: '杂类',
  梅花類: '梅花类',
  閒適類: '闲适类',
  送別類: '送别类',
  拗字類: '拗字类',
  變體類: '变体类',
  着題類: '着题类',
  陵廟類: '陵庙类',
  旅況類: '旅况类',
  邊塞類: '边塞类',
  宮閫類: '宫阃类',
  忠憤類: '忠愤类',
  山巖類: '山岩类',
  川泉類: '川泉类',
  論詩類: '论诗类',
  技藝類: '技艺类',
  遠外類: '远外类',
  消遣類: '消遣类',
  兄弟類: '兄弟类',
  子息類: '子息类',
  寄贈類: '寄赠类',
  遷謫類: '迁谪类',
  疾病類: '疾病类',
  感舊類: '感旧类',
  俠少類: '侠少类',
  釋梵類: '释梵类',
  仙逸類: '仙逸类',
  傷悼類: '伤悼类',
}

export function formatLvsuiCategory(category: string, script: ScriptMode): string {
  const c = (category || '').trim()
  if (!c || script === 'trad') return c
  return LVSUI_CATEGORY_SIMP[c] ?? c.replace(/類$/g, '类')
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
  未应重字: '未應重字',
  未應重字: '未應重字',
  虚字: '虛字相對',
  虛字: '虛字相對',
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
  未應重字: '未应重字',
  未应重字: '未应重字',
  虛字: '虚字相对',
  虚字: '虚字相对',
}

export const NEGATIVE_FEEDBACK_OPTIONS: Array<{
  reason: FeedbackReason
  labelTrad: string
  labelSimp: string
  hintTrad: string
  hintSimp: string
}> = [
  {
    reason: 'syntax_mismatch',
    labelTrad: '句式不合',
    labelSimp: '句式不合',
    hintTrad: '詞組結構或動賓偏正不對稱，循此避開同類失配句式',
    hintSimp: '词组结构或动宾偏正不对称，循此避开同类失配句式',
  },
  {
    reason: 'topo_mismatch',
    labelTrad: '未應重字',
    labelSimp: '未应重字',
    hintTrad: '未呼應出句的複字回環或疊字句格，改為嚴守同格複字',
    hintSimp: '未呼应出句的复字回环或叠字句格，改为严守同格复字',
  },
  {
    reason: 'char_repeat',
    labelTrad: '重字意重',
    labelSimp: '重字意重',
    hintTrad: '上下聯重字犯忌或語意雷同，過濾重字與意重候選',
    hintSimp: '上下联重字犯忌或语意雷同，过滤重字与意重候选',
  },
  {
    reason: 'meaning_mismatch',
    labelTrad: '詞意未洽',
    labelSimp: '词意未洽',
    hintTrad: '名物詞義或意境不相投合，另尋他類佳句',
    hintSimp: '名物词义或意境不相投合，另寻他类佳句',
  },
]

export function formatPoeticTag(tag: string, script: ScriptMode): string {
  if (script === 'trad') {
    return TAG_TO_TRAD[tag] ?? tag
  }
  return TAG_TO_SIMP[tag] ?? tag
}

export function formatTierLabel(tier: TierId, script: ScriptMode): string {
  const mapTrad: Record<TierId, string> = {
    T0: '全律',
    T1: '寬律',
    T2: '半律',
    T3: '唯尾',
  }
  const mapSimp: Record<TierId, string> = {
    T0: '全律',
    T1: '宽律',
    T2: '半律',
    T3: '唯尾',
  }
  return script === 'trad' ? mapTrad[tier] ?? tier : mapSimp[tier] ?? tier
}

export function formatTierTitle(tier: TierId, script: ScriptMode): string {
  const descTrad: Record<TierId, string> = {
    T0: '全律：節奏要處與句中平仄皆嚴密相對',
    T1: '寬律：二四（六）節奏位平仄相對，一三（五）不論',
    T2: '半律：句中節奏位半數平仄相對，末字合律',
    T3: '唯尾：古風寬格，唯守末字上仄下平，不拘句中平仄',
  }
  const descSimp: Record<TierId, string> = {
    T0: '全律：节奏要处与句中平仄皆严密相对',
    T1: '宽律：二四（六）节奏位平仄相对，一三（五）不论',
    T2: '半律：句中节奏位半数平仄相对，末字合律',
    T3: '唯尾：古风宽格，唯守末字上仄下平，不拘句中平仄',
  }
  return script === 'trad' ? descTrad[tier] ?? tier : descSimp[tier] ?? tier
}

export function formatGridCornerSeal(
  tag: string,
  script: ScriptMode
): { text: string; title: string } | null {
  if (!tag) return null
  if (tag === '#') {
    return {
      text: uiText('類', '类', script),
      title: uiText('名物同類相稱', '名物同类相称', script),
    }
  }
  if (tag === '=') {
    return {
      text: uiText('重', '重', script),
      title: uiText('詞義相重', '词义相重', script),
    }
  }
  if (tag === '↔') {
    return {
      text: uiText('反', '反', script),
      title: uiText('反義相成', '反义相成', script),
    }
  }
  if (tag === '⟳') {
    return {
      text: uiText('環', '环', script),
      title: uiText('句內重字回環相應', '句内重字回环相应', script),
    }
  }
  if (tag === '虚字' || tag === '虛字') {
    return {
      text: uiText('虛', '虚', script),
      title: uiText('虛字相對不忌同字', '虚字相对不忌同字', script),
    }
  }
  return { text: tag, title: tag }
}

export function formatRelationBadge(cell: CharGridCell, script: ScriptMode): string {
  const raw = cell.relation_tag || ''
  if (!raw) return ''
  if (raw === '虚字' || raw === '虛字') {
    return uiText('虛字相對', '虚字相对', script)
  }
  const mapTrad: Record<string, string> = {
    '#': '同類相稱',
    '=': '詞義相重',
    '↔': '反義相成',
    '⟳': '疊字回環',
  }
  const mapSimp: Record<string, string> = {
    '#': '同类相称',
    '=': '词义相重',
    '↔': '反义相成',
    '⟳': '叠字回环',
  }
  return script === 'trad' ? mapTrad[raw] || raw : mapSimp[raw] || raw
}

/**
 * Translate backend diagnostic strings into natural, non-technical classical poetics commentary
 * respecting the active Traditional / Simplified view mode.
 */
export function humanizeDiagnostic(raw: string, script: ScriptMode): string {
  const s = (raw || '').trim()
  if (!s) return ''

  if (s.includes('路径 II') || s.includes('正反双否定')) {
    return uiText(
      '全句合掌：上下聯一正一反實述同一意思，語意複沓，詩家大忌。',
      '全句合掌：上下联一正一反实述同一意思，语意复沓，诗家大忌。',
      script
    )
  }
  if (s.includes('路径 I') || (s.startsWith('全句合掌') && !s.includes('疑似'))) {
    return uiText(
      '全句合掌：上下聯多處實詞同義相重，意脈雷同，宜避複沓。',
      '全句合掌：上下联多处实词同义相重，意脉雷同，宜避复沓。',
      script
    )
  }
  if (s.includes('疑似合掌')) {
    return uiText(
      '疑似合掌：上下聯意境相近，雖無同義複沓之實，集句時可留意避重。',
      '疑似合掌：上下联意境相近，虽无同义复沓之实，集句时可留意避重。',
      script
    )
  }
  if (s.includes('局部意重')) {
    const m = s.match(/（([^，）]+)/)
    const detail = m ? `（${m[1]}）` : ''
    return uiText(
      `局部意重：句中有對位實詞字義相近${detail}，微損空靈。`,
      `局部意重：句中有对位实词字义相近${detail}，微损空灵。`,
      script
    )
  }
  if (s.includes('无情对') || s.includes('無情對')) {
    return uiText(
      '無情巧對：逐字本義皆工整相對，而連綴成句後語意迥別，別具諧趣。',
      '无情巧对：逐字本义皆工整相对，而连缀成句后语意迥别，别具谐趣。',
      script
    )
  }
  if (s.includes('句内自重拓扑') || s.includes('回环巧对')) {
    const posMatch = s.match(/\[([0-9,\s]+)\]/)
    const posHint = posMatch
      ? uiText(`（第 ${posMatch[1].replace(/\s+/g, '')} 字）`, `（第 ${posMatch[1].replace(/\s+/g, '')} 字）`, script)
      : ''
    return uiText(
      `回環巧對：上下聯句內重字位置相應${posHint}，句法回環生姿。`,
      `回环巧对：上下联句内重字位置相应${posHint}，句法回环生姿。`,
      script
    )
  }
  if (s.includes('未应重字') || s.includes('未應重字')) {
    if (s.includes('单侧使用叠字') || s.includes('單側使用疊字')) {
      return uiText(
        '未應重字：出句並無疊字，而配句單側使用疊字，句格未能相稱。',
        '未应重字：出句并无叠字，而配句单侧使用叠字，句格未能相称。',
        script
      )
    }
    return uiText(
      '未應重字：一聯含句內複字回環之格，對句未能以同位複字相呼應。',
      '未应重字：一联含句内复字回环之格，对句未能以同位复字相呼应。',
      script
    )
  }
  if (s.includes('同位重字')) {
    return uiText(
      '同位重字：上下聯同一字位重出相同實字，近體對仗宜避。',
      '同位重字：上下联同一字位重出相同实字，近体对仗宜避。',
      script
    )
  }
  if (s.includes('异位重字')) {
    return uiText(
      '異位重字：上下聯錯位重出相同實字，微犯重字之忌。',
      '异位重字：上下联错位重出相同实字，微犯重字之忌。',
      script
    )
  }
  if (s.includes('句尾虛實') || s.includes('句尾虚实')) {
    return uiText(
      '句尾虛實失稱：一聯以語助虛字收煞，對句卻以實詞作結，句末氣韻未能相稱。',
      '句尾虚实失称：一联以语助虚字收煞，对句却以实词作结，句末气韵未能相称。',
      script
    )
  }
  if (s.includes('偏枯')) {
    return uiText(
      '對仗偏枯：專名、數目或虛實輕重未能兩相勻稱。',
      '对仗偏枯：专名、数目或虚实轻重未能两相匀称。',
      script
    )
  }
  if (s.includes('同平尾')) {
    return uiText(
      '尾字失對：上下聯末字皆為平聲，未合「上仄下平」對格。',
      '尾字失对：上下联末字皆为平声，未合“上仄下平”对格。',
      script
    )
  }
  if (s.includes('同仄尾')) {
    return uiText(
      '尾字失對：上下聯末字皆為仄聲，未合「上仄下平」對格。',
      '尾字失对：上下联末字皆为仄声，未合“上仄下平”对格。',
      script
    )
  }
  if (/反置|互換|互换|颠倒|顛倒|上联末字为平|上聯末字為平/.test(s)) {
    return uiText(
      '上下聯平仄倒置：當前上聯末字為平聲、下聯末字為仄聲，宜互換上下聯以合「上仄下平」。',
      '上下联平仄倒置：当前上联末字为平声、下联末字为仄声，宜互换上下联以合“上仄下平”。',
      script
    )
  }
  if (s.includes('失对')) {
    return uiText(
      '尾字失對：上下聯末字平仄未合「上仄下平」古音定格。',
      '尾字失对：上下联末字平仄未合“上仄下平”古音定格。',
      script
    )
  }
  if (s.includes('反对') || s.includes('反义')) {
    return uiText(
      '反意相成：上下聯一正一反相互映襯，深得「反對為優」之妙。',
      '反意相成：上下联一正一反相互映衬，深得“反对为优”之妙。',
      script
    )
  }
  if (s.includes('借对')) {
    return uiText(
      '借義巧對：借字面別義或諧音成對，巧思天成。',
      '借义巧对：借字面别义或谐音成对，巧思天成。',
      script
    )
  }
  if (s.includes('流水')) {
    return uiText(
      '流水相承：上下聯語意順承連貫，一氣呵成。',
      '流水相承：上下联语意顺承连贯，一气呵成。',
      script
    )
  }

  // Fallback basic Simplified -> Traditional replacements for any remaining diagnostic text
  if (script === 'trad') {
    return s
      .replace(/（-[0-9.]+）/g, '')
      .replace(/\+[0-9.]+/g, '')
      .replace(/上下联/g, '上下聯')
      .replace(/上联/g, '上聯')
      .replace(/下联/g, '下聯')
      .replace(/词/g, '詞')
      .replace(/义/g, '義')
      .replace(/对/g, '對')
      .replace(/声/g, '聲')
      .replace(/专/g, '專')
      .replace(/虚实/g, '虛實')
  }
  return s.replace(/（-[0-9.]+）/g, '')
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
        `請輸入純漢字詩句，勿含標點或空格（發現「${bad}」）`,
        `请输入纯汉字诗句，勿含标点或空格（发现“${bad}”）`,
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
        `請輸入五言（5字）或七言（7字）詩句，當前為 ${charCount} 字`,
        `请输入五言（5字）或七言（7字）诗句，当前为 ${charCount} 字`,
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
      error: uiText('請完整輸入上下聯（五言或七言純漢字）', '请完整输入上下联（五言或七言纯汉字）', script),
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
  const score = Math.min(1.0, sStruct * toneFactor * defectFactor + antiTerm)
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
    const score = Math.min(1.0, sStruct * toneFactor * defectFactor + antiTerm)
    out[i] = {
      ...c,
      live_score: score,
      live_s_struct: sStruct,
      live_tone_factor: toneFactor,
      live_defect_factor: defectFactor,
      live_anti_term: antiTerm,
    }
  }
  out.sort((a, b) => {
    const aHz = a.defects.includes('全句合掌') ? 1 : 0
    const bHz = b.defects.includes('全句合掌') ? 1 : 0
    if (aHz !== bHz) return aHz - bHz
    const aRankScore = a.live_score + (a.feedback_verdict === 'up' ? 0.06 : 0)
    const bRankScore = b.live_score + (b.feedback_verdict === 'up' ? 0.06 : 0)
    return bRankScore - aRankScore || a.line_id - b.line_id
  })
  return out
}
