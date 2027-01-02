export type ScriptMode = 'trad' | 'simp'
export type ThemeMode = 'light' | 'dark'
export type RightTab = 'inspect' | 'explain' | 'basket'
export type MobilePane = 'controls' | 'feed' | 'workbench'

export type BucketId = '5_P' | '5_Z' | '7_P' | '7_Z'
export type TierId = 'T0' | 'T1' | 'T2' | 'T3'
export type DynastyFilter = 'all' | '唐' | '宋'
export type FeedbackVerdict = 'up' | 'down' | 'clear'
export type FeedbackReason =
  | 'good_match'
  | 'topo_mismatch'
  | 'syntax_mismatch'
  | 'char_repeat'
  | 'meaning_mismatch'

export interface ErrorResponse {
  error: string
  message: string
  detail?: Record<string, unknown>
}

export interface ProfileChar {
  index: number
  char_trad: string
  char_simp: string
  tone: 'P' | 'Z' | 'A'
  tone_symbol: '○' | '●' | '◎'
  upos: string
  upos_label_trad: string
  upos_label_simp: string
  sem_classes: string[]
  sem_classes_simp: string[]
}

export type WordStructureTrad =
  | '偏正'
  | '主謂'
  | '動賓'
  | '並列'
  | '動補'
  | '數名'
  | '介賓'
  | '聯綿'
  | '領字'
  | '虛詞'
  | '單字'

export type WordStructureSimp =
  | '偏正'
  | '主谓'
  | '动宾'
  | '并列'
  | '动补'
  | '数名'
  | '介宾'
  | '联绵'
  | '领字'
  | '虚词'
  | '单字'

export type SelfPairSlotType = 'none' | 'head_0_2' | 'cross_2_5' | 'cross_0_3'

export interface ProfileWord {
  span: [number, number]
  text_trad: string
  text_simp: string
  upos: string
  upos_label_trad: string
  upos_label_simp: string
  structure_trad: WordStructureTrad | (string & {})
  structure_simp: WordStructureSimp | (string & {})
}

export interface SelfPairInfo {
  active: boolean
  kind: 'none' | 'antonym' | 'parallel'
  slot_type?: SelfPairSlotType | (string & {})
  label_trad: string
  label_simp: string
  positions: number[]
  is_vo_parallel?: boolean
}

export interface ProfileEvent {
  query_raw: string
  norm_text: string
  text_trad: string
  text_simp: string
  length: number
  inferred_role: 'up' | 'down'
  role_flipped: boolean
  role_label_trad: string
  role_label_simp: string
  target_bucket: BucketId
  can_flip_role: boolean
  ambiguous_simp_notes: string[]
  rhythm_str: string
  intra_topo_id: number
  latency_ms: number
  chars: ProfileChar[]
  words?: ProfileWord[]
  segments?: string[]
  self_pair?: SelfPairInfo
}

export interface RecallPreviewItem {
  line_id: number
  poem_id: number
  text_trad: string
  text_simp: string
  author: string
  author_simp: string
  dynasty: string
  title: string
  title_simp: string
  recall_score: number
  channels: string[]
}

export interface RecallEvent {
  count: number
  target_bucket: string
  channel_counts: Record<string, number>
  latency_ms: number
  preview_top10: RecallPreviewItem[]
}

export type UposMatchLevel = 'exact' | 'broad' | 'mismatch'

export interface CharGridCell {
  pos: number
  up_char_trad: string
  up_char_simp: string
  down_char_trad: string
  down_char_simp: string
  up_upos: string
  down_upos: string
  up_label_trad: string
  up_label_simp: string
  down_label_trad: string
  down_label_simp: string
  upos_match: boolean
  upos_match_level?: UposMatchLevel
  upos_match_label_trad?: string
  upos_match_label_simp?: string
  repeat_conflict?: boolean
  sem_match: boolean
  up_tone: string
  down_tone: string
  up_tone_symbol: string
  down_tone_symbol: string
  tone_rel: 'match' | 'mismatch' | 'flexible'
  tone_match: boolean
  relation_tag: '#' | '=' | '↔' | '⟳' | '虚字' | '虛字' | string
  relation_label_trad: string
  relation_label_simp: string
}

export interface DefectDetail {
  code: string
  badge_trad: string
  badge_simp: string
  chars_trad: string
  chars_simp: string
  up_positions: number[]
  down_positions: number[]
}

export interface TriLayerBorrowNote {
  pos: number
  side: 'up' | 'down'
  char_trad: string
  char_simp: string
  note_trad: string
  note_simp: string
}

export interface TriLayerInfo {
  form_trad: string
  form_simp: string
  relation_trad: string
  relation_simp: string
  reading_trad: string
  reading_simp: string
  borrow_notes: TriLayerBorrowNote[]
}

export interface ScoredCandidate {
  line_id: number
  poem_id: number
  candidate_role: 'up' | 'down' | 'pair'
  text_trad: string
  text_simp: string
  up_text_trad: string
  up_text_simp: string
  down_text_trad: string
  down_text_simp: string
  author: string
  author_simp: string
  dynasty: string
  title: string
  title_simp: string
  s_syn: number
  s_sem: number
  topo_bonus: number
  intra_topo_valid: boolean
  tier: TierId
  tier_gamma: number
  delta_sum: number
  bonus_anti: number
  total_score: number
  styles: string[]
  styles_trad?: string[]
  defects: string[]
  defects_trad?: string[]
  defect_details?: DefectDetail[]
  tri_layer?: TriLayerInfo
  is_same_poem: boolean
  is_origin_couplet?: boolean
  origin_is_parallel?: boolean
  feedback_verdict?: 'up' | 'down' | null
  has_variant: boolean
  char_grid: CharGridCell[]
}

export interface RankedCandidate extends ScoredCandidate {
  live_score: number
  live_s_struct: number
  live_tone_factor: number
  live_defect_factor: number
  live_anti_term: number
}

export interface SliderDomain {
  label?: string
  min: number
  max: number
  step: number
  default: number
}

export interface WeightsConfig {
  alpha: number
  w_t: number
  w_d: number
  w_b: number
  beta_topo: number
  tier_gammas?: Record<TierId, number>
  sliders?: {
    alpha?: SliderDomain
    w_t?: SliderDomain
    w_d?: SliderDomain
  }
}

export interface TopoSummary {
  has_query_topo: boolean
  intra_topo_id: number
  exact_bucket_count: number
  qualified_count: number
  strict_topo_active: boolean
  note_trad: string
  note_simp: string
}

export interface FeedbackSummaryItem {
  line_id: number
  text_trad: string
  text_simp?: string
  reason: FeedbackReason | string
  reason_label_trad: string
  reason_label_simp: string
}

export interface FeedbackSummary {
  active: boolean
  positive_count: number
  negative_count: number
  strict_topo: boolean
  strict_no_repeat: boolean
  positive_line_ids: number[]
  excluded_line_ids: number[]
  positive_items: FeedbackSummaryItem[]
  dismissed_items: FeedbackSummaryItem[]
}

export interface RerankEvent {
  degraded: boolean
  degrade_reason: string | null
  latency_ms: number
  weights: WeightsConfig
  candidates: ScoredCandidate[]
  origin_couplets?: ScoredCandidate[]
  topo_summary?: TopoSummary | null
  feedback_summary?: FeedbackSummary
}

export interface ExplainResponse extends ScoredCandidate {
  degraded: boolean
  degrade_reason: string | null
  latency_ms: number
  weights: WeightsConfig
  up_profile: ProfileEvent
  down_profile: ProfileEvent
  tail_tone_valid: boolean
  tail_diagnostic: string | null
  roles_reversed?: boolean
  diagnostics: string[]
  score_breakdown: Record<string, number>
}

export interface SearchHistoryItem {
  raw: string
  normTrad: string
  normSimp: string
}

export interface PoemLineItem {
  line_id: number | null
  index: number
  couplet_idx: number
  side: number
  text_trad: string
  text_simp: string
  is_highlighted: boolean
}

export interface LvsuiInfo {
  lvsui_id: number
  volume: number
  category: string
  meter: number
  title: string
  title_simp: string
  author: string
  author_simp: string
  edit_distance: number
  fanghui_comment: string
  fanghui_comment_simp: string
}

export interface LineVariant {
  line_id: number
  source: string
  variant_text_trad: string
  variant_text_simp: string
  diff_positions: number[]
}

export interface LineDetailResponse {
  line_id: number
  poem_id: number
  dynasty: string
  author: string
  author_simp: string
  title: string
  title_simp: string
  volume: string
  text_trad: string
  text_simp: string
  highlight_index: number
  lines: PoemLineItem[]
  full_text_trad: string
  full_text_simp: string
  lvsui_info: LvsuiInfo | null
  variants: LineVariant[]
}

export interface HealthzResponse {
  status: 'ok' | 'degraded' | 'starting'
  warmed_up: boolean
  degraded_mode: boolean
  rss_mb: number
  uptime_sec: number
  onnx_threads: number
  rerank_concurrency_limit: number
  buckets: Record<string, number>
  caches: Record<string, { size: number; maxsize: number; hits: number; misses: number; hit_rate: number }>
  corpus: Record<string, number>
}

export interface BasketItem {
  id: string
  savedAt: string
  sourceMode: 'search' | 'explain'
  lineId: number | null
  upTrad: string
  upSimp: string
  downTrad: string
  downSimp: string
  queryRole: 'up' | 'down' | 'pair'
  dynasty: string
  authorTrad: string
  authorSimp: string
  titleTrad: string
  titleSimp: string
  tier: TierId
  score: number
  styles: string[]
  defects: string[]
  isSamePoem: boolean
  note: string
}
