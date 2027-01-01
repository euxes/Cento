<script setup lang="ts">
import { computed, nextTick, onBeforeUnmount, onMounted, ref, shallowRef, watch } from 'vue'
import BasketPanel from './components/BasketPanel.vue'
import CandidateCard from './components/CandidateCard.vue'
import FreeEvaluatorPanel from './components/FreeEvaluatorPanel.vue'
import InspectorPanel from './components/InspectorPanel.vue'
import type {
  BasketItem,
  DynastyFilter,
  FeedbackReason,
  FeedbackSummary,
  FeedbackVerdict,
  HealthzResponse,
  MobilePane,
  ProfileEvent,
  RankedCandidate,
  RecallEvent,
  RightTab,
  ScoredCandidate,
  ScriptMode,
  SearchHistoryItem,
  ThemeMode,
  TierId,
  TopoSummary,
  WeightsConfig,
} from './types'
import { fetchStats, fetchWeights, resetQueryFeedback, streamSearch, submitFeedback } from './utils/api'
import {
  buildBasketId,
  createBasketItemFromCandidate,
  loadBasketFromStorage,
  saveBasketToStorage,
} from './utils/exportBasket'
import {
  compactPosLabel,
  DEFAULT_WEIGHTS,
  describeAlphaSlider,
  describeDefectSlider,
  describeToneSlider,
  formatCadenceBadge,
  formatMeterAndRhythm,
  formatPoeticTag,
  formatScorePoints,
  formatSelfPairBadge,
  formatTierLabel,
  formatTierTitle,
  formatWordCapsule,
  isFullHezhang,
  isOriginCoupletParallel,
  loadSearchHistoryFromStorage,
  matchesDynastyFilter,
  normalizeDynastyLabel,
  parseCadenceBreaks,
  rerankCandidatesInMemory,
  saveSearchHistoryToStorage,
  SEARCH_PRESETS,
  toneCharLabel,
  uiText,
  upsertSearchHistoryItem,
  validateVerseInput,
} from './utils/poetics'

// Global View & Theme Preferences
const script = ref<ScriptMode>(
  (localStorage.getItem('cento_script') as ScriptMode) === 'simp' ? 'simp' : 'trad'
)
const theme = ref<ThemeMode>(
  document.documentElement.dataset.theme === 'dark' ? 'dark' : 'light'
)
const rightTab = ref<RightTab>('inspect')
const mobilePane = ref<MobilePane>('feed')

const feedScrollRef = ref<HTMLElement | null>(null)
const workbenchScrollRef = ref<HTMLElement | null>(null)

function syncDocumentMeta(mode: ScriptMode): void {
  document.documentElement.lang = mode === 'trad' ? 'zh-Hant' : 'zh-Hans'
  document.title =
    mode === 'trad'
      ? '集句 · Cento — 全唐詩全宋詩集句尋對與評聯雅集'
      : '集句 · Cento — 全唐诗全宋诗集句寻对与评联雅集'
}

function setScript(mode: ScriptMode): void {
  script.value = mode
  syncDocumentMeta(mode)
  try {
    localStorage.setItem('cento_script', mode)
  } catch {
    // ignore storage failure
  }
}

function toggleTheme(): void {
  const next: ThemeMode = theme.value === 'dark' ? 'light' : 'dark'
  theme.value = next
  document.documentElement.dataset.theme = next
  try {
    localStorage.setItem('cento_theme', next)
  } catch {
    // ignore storage failure
  }
}

// Calibration Weights & 3 Preference Sliders
const calibratedDefaults = ref<WeightsConfig>({ ...DEFAULT_WEIGHTS })
const alpha = ref<number>(DEFAULT_WEIGHTS.alpha)
const wt = ref<number>(DEFAULT_WEIGHTS.w_t)
const wd = ref<number>(DEFAULT_WEIGHTS.w_d)
const wb = ref<number>(DEFAULT_WEIGHTS.w_b)

function resetSlidersToDefault(): void {
  alpha.value = calibratedDefaults.value.alpha
  wt.value = calibratedDefaults.value.w_t
  wd.value = calibratedDefaults.value.w_d
  wb.value = calibratedDefaults.value.w_b
}

// Query & Stream State
const queryInput = ref('')
const flipRole = ref(false)
const searching = ref(false)
const streamStage = ref<'idle' | 'profile' | 'recall' | 'rerank' | 'error'>('idle')
const searchError = ref<string | null>(null)

const profileData = shallowRef<ProfileEvent | null>(null)
const recallData = shallowRef<RecallEvent | null>(null)
const rawCandidates = shallowRef<ScoredCandidate[]>([])
const originCouplets = shallowRef<ScoredCandidate[]>([])
const topoSummary = shallowRef<TopoSummary | null>(null)
const feedbackSummary = shallowRef<FeedbackSummary | null>(null)
const strictTopoOnly = ref(false)
const feedbackPending = ref(false)
const showDismissedList = ref(false)
const degradedMode = ref(false)

// Core Cento Filters (both ON by default)
const crossPoemOnly = ref(true)
const foldFullHezhang = ref(true)
const dynastyFilter = ref<DynastyFilter>('all')
const tierFilter = ref<'all' | TierId>('all')
const showAll100 = ref(false)
const endorsedOnly = ref(false)
let endorsedJumpCursor = 0

interface FeedbackUndoToast {
  lineId: number
  textTrad: string
  textSimp: string
  appliedVerdict: FeedbackVerdict
  restoreVerdict: FeedbackVerdict
  restoreReason?: FeedbackReason
}

const feedbackToast = ref<FeedbackUndoToast | null>(null)
let toastTimer: ReturnType<typeof setTimeout> | null = null

function clearFeedbackToast(): void {
  if (toastTimer !== null) {
    clearTimeout(toastTimer)
    toastTimer = null
  }
  feedbackToast.value = null
}

function showFeedbackToast(toast: FeedbackUndoToast): void {
  clearFeedbackToast()
  feedbackToast.value = toast
  toastTimer = setTimeout(() => {
    toastTimer = null
    feedbackToast.value = null
  }, 9000)
}

// Selection & Right Workbench
const selectedLineId = ref<number | null>(null)
const explainSeedPair = ref<{ up: string; down: string; nonce: number } | null>(null)
const serverStats = shallowRef<HealthzResponse | null>(null)

// Basket & Persistent Search History State
const basketItems = ref<BasketItem[]>(loadBasketFromStorage())
const basketIdSet = computed(() => new Set(basketItems.value.map((b) => b.id)))
const searchHistory = ref<SearchHistoryItem[]>(loadSearchHistoryFromStorage())

watch(
  basketItems,
  (items) => {
    saveBasketToStorage(items)
  },
  { deep: true }
)

function isCandidateInBasket(c: ScoredCandidate): boolean {
  return basketIdSet.value.has(buildBasketId(c.up_text_trad, c.down_text_trad))
}

function isPairInBasket(upTrad: string, downTrad: string): boolean {
  return basketIdSet.value.has(buildBasketId(upTrad, downTrad))
}

function toggleCandidateBasket(c: ScoredCandidate, score: number, mode: 'search' | 'explain'): void {
  const id = buildBasketId(c.up_text_trad, c.down_text_trad)
  const idx = basketItems.value.findIndex((item) => item.id === id)
  if (idx >= 0) {
    basketItems.value.splice(idx, 1)
  } else {
    basketItems.value.unshift(createBasketItemFromCandidate(c, score, mode))
  }
}

function updateBasketNote(id: string, note: string): void {
  const found = basketItems.value.find((item) => item.id === id)
  if (found) {
    found.note = note
  }
}

function removeBasketItem(id: string): void {
  basketItems.value = basketItems.value.filter((item) => item.id !== id)
}

function clearBasket(): void {
  basketItems.value = []
}

// Instant Client-Side Validation + 250ms Debounce + AbortController
const inputValidation = computed(() => validateVerseInput(queryInput.value, script.value))

let debounceTimer: ReturnType<typeof setTimeout> | null = null
let activeSearchAbort: AbortController | null = null
let lastExecutedKey = ''
let queryEpoch = 0

function cancelPendingSearch(): void {
  if (debounceTimer !== null) {
    clearTimeout(debounceTimer)
    debounceTimer = null
  }
  if (activeSearchAbort) {
    activeSearchAbort.abort()
    activeSearchAbort = null
  }
}

function resetFeedScroll(): void {
  if (feedScrollRef.value) {
    feedScrollRef.value.scrollTop = 0
  }
  if (window.scrollY > 0) {
    window.scrollTo({ top: 0 })
  }
}

async function executeSearch(
  cleanedQuery: string,
  flip: boolean,
  options: { preserveScroll?: boolean; strictTopo?: boolean } = {}
): Promise<void> {
  cancelPendingSearch()
  if (!options.preserveScroll) {
    resetFeedScroll()
  }
  const useStrictTopo = options.strictTopo ?? strictTopoOnly.value
  lastExecutedKey = `${cleanedQuery}__${flip ? '1' : '0'}__${useStrictTopo ? '1' : '0'}`
  searchError.value = null
  searching.value = true
  streamStage.value = 'profile'
  if (!options.preserveScroll) {
    queryEpoch += 1
    showAll100.value = false
    endorsedOnly.value = false
    endorsedJumpCursor = 0
    clearFeedbackToast()
    rawCandidates.value = []
    originCouplets.value = []
    topoSummary.value = null
    feedbackSummary.value = null
    recallData.value = null
  }

  const controller = new AbortController()
  activeSearchAbort = controller

  try {
    await streamSearch(
      cleanedQuery,
      flip,
      {
        onProfile(ev) {
          if (controller.signal.aborted) return
          profileData.value = ev
          streamStage.value = 'profile'
          const normTrad = (ev.text_trad || ev.norm_text || cleanedQuery).trim()
          const normSimp = (ev.text_simp || normTrad).trim()
          if (normTrad) {
            searchHistory.value = upsertSearchHistoryItem(searchHistory.value, {
              raw: cleanedQuery,
              normTrad,
              normSimp: normSimp || normTrad,
            })
            saveSearchHistoryToStorage(searchHistory.value)
          }
        },
        onRecall(ev) {
          if (controller.signal.aborted) return
          recallData.value = ev
          streamStage.value = 'recall'
        },
        onRerank(ev) {
          if (controller.signal.aborted) return
          degradedMode.value = Boolean(ev.degraded)
          if (ev.weights && typeof ev.weights.w_b === 'number') {
            wb.value = ev.weights.w_b
          }
          rawCandidates.value = ev.candidates || []
          originCouplets.value = ev.origin_couplets || []
          topoSummary.value = ev.topo_summary || null
          feedbackSummary.value = ev.feedback_summary || null
          if (ev.topo_summary) {
            strictTopoOnly.value = Boolean(ev.topo_summary.strict_topo_active)
          }
          streamStage.value = 'rerank'
        },
      },
      controller.signal,
      useStrictTopo
    )
  } catch (err) {
    if (controller.signal.aborted) return
    streamStage.value = 'error'
    searchError.value =
      err instanceof Error ? err.message : uiText('檢索服務暫時無法連接', '检索服务暂时无法连接', script.value)
  } finally {
    if (activeSearchAbort === controller) {
      searching.value = false
      activeSearchAbort = null
    }
  }
}

function handleQueryInput(raw: string): void {
  queryInput.value = raw
  searchError.value = null

  if (debounceTimer !== null) {
    clearTimeout(debounceTimer)
    debounceTimer = null
  }

  const check = validateVerseInput(raw, script.value)
  const currentKey = check.valid
    ? `${check.cleaned}__${flipRole.value ? '1' : '0'}__${strictTopoOnly.value ? '1' : '0'}`
    : ''
  if (check.valid && currentKey === lastExecutedKey && streamStage.value === 'rerank' && !searching.value) {
    return
  }

  queryEpoch += 1
  lastExecutedKey = ''
  flipRole.value = false
  strictTopoOnly.value = false
  endorsedOnly.value = false
  endorsedJumpCursor = 0
  showDismissedList.value = false
  feedbackSummary.value = null
  clearFeedbackToast()

  if (activeSearchAbort) {
    activeSearchAbort.abort()
    activeSearchAbort = null
    searching.value = false
  }

  if (!check.valid) {
    return
  }

  debounceTimer = setTimeout(() => {
    debounceTimer = null
    const key = `${check.cleaned}__0__0`
    if (key !== lastExecutedKey || streamStage.value === 'idle' || streamStage.value === 'error') {
      void executeSearch(check.cleaned, false)
    }
  }, 250)
}

function submitSearchImmediate(): void {
  const check = validateVerseInput(queryInput.value, script.value)
  if (!check.valid) {
    if (!check.cleaned) {
      searchError.value = uiText(
        '請輸入五言（5字）或七言（7字）純漢字詩句',
        '请输入五言（5字）或七言（7字）纯汉字诗句',
        script.value
      )
    }
    return
  }
  void executeSearch(check.cleaned, flipRole.value)
}

function applySearchPreset(verse: string): void {
  queryEpoch += 1
  queryInput.value = verse
  flipRole.value = false
  strictTopoOnly.value = false
  endorsedOnly.value = false
  endorsedJumpCursor = 0
  showDismissedList.value = false
  feedbackSummary.value = null
  clearFeedbackToast()
  void executeSearch(verse, false, { strictTopo: false })
}

function applySearchHistory(item: SearchHistoryItem): void {
  const verse = script.value === 'trad' ? item.normTrad : item.normSimp
  applySearchPreset(verse)
}

function removeSearchHistoryItem(normTrad: string): void {
  searchHistory.value = searchHistory.value.filter((it) => it.normTrad !== normTrad)
  saveSearchHistoryToStorage(searchHistory.value)
}

function clearSearchHistory(): void {
  searchHistory.value = []
  saveSearchHistoryToStorage([])
}

async function handleToggleStrictTopo(): Promise<void> {
  const q = profileData.value?.norm_text || inputValidation.value.cleaned
  if (!q) return
  const next = !strictTopoOnly.value
  strictTopoOnly.value = next
  await executeSearch(q, flipRole.value, { preserveScroll: true, strictTopo: next })
}

async function handleCardFeedback(
  cand: RankedCandidate,
  verdict: FeedbackVerdict,
  reason?: FeedbackReason,
  fromUndo = false
): Promise<void> {
  const q = profileData.value?.norm_text || inputValidation.value.cleaned
  if (!q || feedbackPending.value) return
  const reqEpoch = queryEpoch
  const reqRole = flipRole.value

  const container = feedScrollRef.value
  const anchorEl =
    container?.querySelector<HTMLElement>(`[data-line-id="${cand.line_id}"]`) ?? null
  const anchorViewportTop = anchorEl ? anchorEl.getBoundingClientRect().top : null
  const prevVerdict: FeedbackVerdict =
    cand.feedback_verdict === 'up'
      ? 'up'
      : cand.feedback_verdict === 'down'
        ? 'down'
        : 'clear'

  feedbackPending.value = true
  try {
    const res = await submitFeedback({
      query: q,
      flip_role: reqRole,
      candidate_line_id: cand.line_id,
      candidate_trad: cand.text_trad,
      verdict,
      reason,
    })
    if (reqEpoch !== queryEpoch || flipRole.value !== reqRole) return
    feedbackSummary.value = res.feedback_summary
    if (verdict === 'down' && reason === 'topo_mismatch') {
      strictTopoOnly.value = true
    } else if (verdict === 'clear') {
      strictTopoOnly.value = Boolean(res.feedback_summary?.strict_topo)
    }
    await executeSearch(q, reqRole, {
      preserveScroll: true,
      strictTopo: strictTopoOnly.value,
    })
    if (reqEpoch !== queryEpoch || flipRole.value !== reqRole) return

    if (verdict !== 'down') {
      const nextIdx = filteredPartition.value.main.findIndex(
        (item) => item.line_id === cand.line_id
      )
      if (nextIdx >= 30 && !showAll100.value) {
        showAll100.value = true
      }
    }

    await nextTick()

    if (anchorViewportTop !== null && feedScrollRef.value && verdict !== 'down') {
      const updatedEl = feedScrollRef.value.querySelector<HTMLElement>(
        `[data-line-id="${cand.line_id}"]`
      )
      if (updatedEl) {
        const nextTop = updatedEl.getBoundingClientRect().top
        const delta = nextTop - anchorViewportTop
        if (Math.abs(delta) > 1) {
          feedScrollRef.value.scrollTop += delta
        }
      }
    }

    if (fromUndo) {
      clearFeedbackToast()
    } else {
      showFeedbackToast({
        lineId: cand.line_id,
        textTrad: cand.text_trad,
        textSimp: cand.text_simp || cand.text_trad,
        appliedVerdict: verdict,
        restoreVerdict: prevVerdict,
        restoreReason: prevVerdict === 'up' ? 'good_match' : undefined,
      })
    }
  } catch (err) {
    if (reqEpoch === queryEpoch) {
      searchError.value =
        err instanceof Error ? err.message : uiText('評聯反饋提交失敗', '评联反馈提交失败', script.value)
    }
  } finally {
    feedbackPending.value = false
  }
}

async function handleUndoFeedbackToast(): Promise<void> {
  const toast = feedbackToast.value
  if (!toast || feedbackPending.value) return
  const existing = allRankedCandidates.value.find((c) => c.line_id === toast.lineId)
  if (existing) {
    await handleCardFeedback(
      existing,
      toast.restoreVerdict,
      toast.restoreReason,
      true
    )
    return
  }
  // Dismissed candidate is no longer in `allRankedCandidates` -> restore via `handleUndoDismissedItem`
  clearFeedbackToast()
  await handleUndoDismissedItem(toast.lineId, toast.textTrad)
}

async function handleUndoDismissedItem(lineId: number, textTrad: string): Promise<void> {
  const q = profileData.value?.norm_text || inputValidation.value.cleaned
  if (!q || feedbackPending.value) return
  const reqEpoch = queryEpoch
  const reqRole = flipRole.value
  feedbackPending.value = true
  try {
    const res = await submitFeedback({
      query: q,
      flip_role: reqRole,
      candidate_line_id: lineId,
      candidate_trad: textTrad,
      verdict: 'clear',
    })
    if (reqEpoch !== queryEpoch || flipRole.value !== reqRole) return
    feedbackSummary.value = res.feedback_summary
    strictTopoOnly.value = Boolean(res.feedback_summary?.strict_topo)
    await executeSearch(q, reqRole, {
      preserveScroll: true,
      strictTopo: strictTopoOnly.value,
    })
  } catch (err) {
    if (reqEpoch === queryEpoch) {
      searchError.value =
        err instanceof Error ? err.message : uiText('撤銷反饋失敗', '撤销反馈失败', script.value)
    }
  } finally {
    feedbackPending.value = false
  }
}

async function handleResetAllFeedback(): Promise<void> {
  const q = profileData.value?.norm_text || inputValidation.value.cleaned
  if (!q || feedbackPending.value) return
  const reqEpoch = queryEpoch
  const reqRole = flipRole.value
  feedbackPending.value = true
  try {
    const res = await resetQueryFeedback(q, reqRole)
    if (reqEpoch !== queryEpoch || flipRole.value !== reqRole) return
    feedbackSummary.value = res.feedback_summary
    strictTopoOnly.value = false
    endorsedOnly.value = false
    showDismissedList.value = false
    clearFeedbackToast()
    await executeSearch(q, reqRole, { preserveScroll: true, strictTopo: false })
  } catch (err) {
    if (reqEpoch === queryEpoch) {
      searchError.value =
        err instanceof Error ? err.message : uiText('重置偏好失敗', '重置偏好失败', script.value)
    }
  } finally {
    feedbackPending.value = false
  }
}

function handleFlipRole(): void {
  const check = validateVerseInput(queryInput.value, script.value)
  if (!check.valid) return
  flipRole.value = !flipRole.value
  void executeSearch(check.cleaned, flipRole.value)
}

// Instant In-Memory Rerank over Top-100
const allRankedCandidates = computed<RankedCandidate[]>(() => {
  const list = rawCandidates.value
  if (list.length === 0) return []
  return rerankCandidatesInMemory(list, alpha.value, wt.value, wd.value, wb.value)
})

const endorsedCandidates = computed<RankedCandidate[]>(() =>
  allRankedCandidates.value.filter((c) => c.feedback_verdict === 'up')
)

const endorsedCount = computed(() => endorsedCandidates.value.length)

watch(endorsedCount, (cnt) => {
  if (cnt === 0 && endorsedOnly.value) {
    endorsedOnly.value = false
  }
})

function toggleEndorsedOnly(): void {
  endorsedOnly.value = !endorsedOnly.value
  resetFeedScroll()
}

async function jumpToEndorsedCandidate(): Promise<void> {
  const list = endorsedCandidates.value
  if (list.length === 0) return
  const target = list[endorsedJumpCursor % list.length]
  endorsedJumpCursor = (endorsedJumpCursor + 1) % list.length

  const idxInMain = filteredPartition.value.main.findIndex(
    (c) => c.line_id === target.line_id
  )
  if (idxInMain < 0) {
    endorsedOnly.value = true
  } else if (idxInMain >= 30 && !showAll100.value) {
    showAll100.value = true
  }
  selectedLineId.value = target.line_id
  await nextTick()
  const container = feedScrollRef.value
  const cardEl = container?.querySelector<HTMLElement>(
    `[data-line-id="${target.line_id}"]`
  )
  if (container && cardEl) {
    const containerRect = container.getBoundingClientRect()
    const cardRect = cardEl.getBoundingClientRect()
    container.scrollTop += cardRect.top - containerRect.top - 56
  }
}

const filteredPartition = computed(() => {
  const main: RankedCandidate[] = []
  const foldedHezhang: RankedCandidate[] = []
  let hiddenSamePoemCount = 0

  for (const c of allRankedCandidates.value) {
    if (endorsedOnly.value) {
      if (c.feedback_verdict === 'up') {
        main.push(c)
      }
      continue
    }
    if (crossPoemOnly.value && c.is_same_poem) {
      hiddenSamePoemCount++
      continue
    }
    if (!matchesDynastyFilter(c.dynasty, dynastyFilter.value)) {
      continue
    }
    if (tierFilter.value !== 'all' && c.tier !== tierFilter.value) {
      continue
    }
    if (foldFullHezhang.value && isFullHezhang(c)) {
      foldedHezhang.push(c)
    } else {
      main.push(c)
    }
  }

  return {
    main,
    foldedHezhang,
    hiddenSamePoemCount,
  }
})

const visibleCandidates = computed<RankedCandidate[]>(() => {
  const list = filteredPartition.value.main
  return showAll100.value || endorsedOnly.value ? list : list.slice(0, 30)
})

watch(
  () => filteredPartition.value.main,
  (mainList) => {
    if (mainList.length === 0) {
      if (filteredPartition.value.foldedHezhang.length > 0) {
        selectedLineId.value = filteredPartition.value.foldedHezhang[0].line_id
      } else {
        selectedLineId.value = null
      }
      return
    }
    const stillExists = mainList.some((c) => c.line_id === selectedLineId.value)
    if (!stillExists) {
      selectedLineId.value = mainList[0].line_id
    }
  }
)

const allRankedOriginCouplets = computed<RankedCandidate[]>(() => {
  const list = originCouplets.value
  if (list.length === 0) return []
  return rerankCandidatesInMemory(list, alpha.value, wt.value, wd.value, wb.value)
})

const primaryOriginCouplet = computed<RankedCandidate | null>(
  () => allRankedOriginCouplets.value[0] || null
)

const isPrimaryOriginParallel = computed<boolean>(() =>
  primaryOriginCouplet.value ? isOriginCoupletParallel(primaryOriginCouplet.value) : true
)

const profileCadenceBreaksSet = computed<Set<number>>(
  () =>
    new Set(
      profileData.value
        ? parseCadenceBreaks(profileData.value.rhythm_str, profileData.value.segments)
        : []
    )
)

const profileSelfPairPosSet = computed<Set<number>>(
  () =>
    new Set(
      profileData.value?.self_pair?.active
        ? profileData.value.self_pair.positions || []
        : []
    )
)

const profileCadenceBadge = computed(() =>
  profileData.value ? formatCadenceBadge(profileData.value, script.value) : null
)

const profileSelfPairLabel = computed(() =>
  profileData.value ? formatSelfPairBadge(profileData.value.self_pair, script.value) : null
)

const profileWordCapsules = computed(() =>
  profileData.value?.words
    ? profileData.value.words.map((w) => formatWordCapsule(w, script.value))
    : []
)

const feedbackToastMessage = computed(() => {
  const t = feedbackToast.value
  if (!t) return ''
  const verse = script.value === 'trad' ? t.textTrad : t.textSimp
  if (t.appliedVerdict === 'up') {
    return uiText(`已標「${verse}」為佳對標尺`, `已标“${verse}”为佳对标尺`, script.value)
  }
  if (t.appliedVerdict === 'down') {
    return uiText(`已隱去失對「${verse}」並重尋`, `已隐去失对“${verse}”并重寻`, script.value)
  }
  return uiText(`已取消「${verse}」之佳對標記`, `已取消“${verse}”之佳对标记`, script.value)
})

const selectedCandidate = computed<RankedCandidate | null>(() => {
  if (selectedLineId.value === null) return null
  return (
    allRankedCandidates.value.find((c) => c.line_id === selectedLineId.value) ||
    allRankedOriginCouplets.value.find((c) => c.line_id === selectedLineId.value) ||
    null
  )
})

function selectCandidateCard(c: RankedCandidate): void {
  selectedLineId.value = c.line_id
  rightTab.value = 'inspect'
  mobilePane.value = 'workbench'
  if (workbenchScrollRef.value) {
    workbenchScrollRef.value.scrollTop = 0
  }
}

function sendCandidateToExplain(up: string, down: string): void {
  explainSeedPair.value = { up, down, nonce: Date.now() }
  rightTab.value = 'explain'
  mobilePane.value = 'workbench'
  if (workbenchScrollRef.value) {
    workbenchScrollRef.value.scrollTop = 0
  }
}

const roleBadgeText = computed(() => {
  const p = profileData.value
  if (!p) return ''
  if (p.inferred_role === 'up') {
    return uiText('仄尾 · 求下聯', '仄尾 · 求下联', script.value)
  }
  return uiText('平尾 · 求上聯', '平尾 · 求上联', script.value)
})

const statusTooltipText = computed(() => {
  const st = serverStats.value
  if (!st || !st.corpus) return ''
  const poems = st.corpus.poems ? st.corpus.poems.toLocaleString() : ''
  const lines = st.corpus.lines ? st.corpus.lines.toLocaleString() : ''
  return uiText(
    `已載入唐宋詩 ${poems} 首 · 五七言 ${lines} 句`,
    `已载入唐宋诗 ${poems} 首 · 五七言 ${lines} 句`,
    script.value
  )
})

onMounted(() => {
  syncDocumentMeta(script.value)
  void fetchWeights()
    .then((w) => {
      calibratedDefaults.value = {
        ...DEFAULT_WEIGHTS,
        ...w,
      }
      alpha.value = calibratedDefaults.value.alpha
      wt.value = calibratedDefaults.value.w_t
      wd.value = calibratedDefaults.value.w_d
      wb.value = calibratedDefaults.value.w_b
    })
    .catch(() => {
      // Offline safe fallback
    })

  void fetchStats()
    .then((st) => {
      serverStats.value = st
    })
    .catch(() => {
      // Non-blocking status badge
    })
})

onBeforeUnmount(() => {
  cancelPendingSearch()
  clearFeedbackToast()
})
</script>

<template>
  <div class="app-shell" :class="{ 'root-dark-thumb': theme === 'dark' }">
    <!-- Top Scholarly Header -->
    <header class="top-header">
      <div class="brand-group">
        <svg
          class="brand-seal"
          viewBox="0 0 64 64"
          aria-hidden="true"
          focusable="false"
        >
          <rect x="3" y="3" width="58" height="58" rx="8" fill="#991B1B" />
          <rect
            x="8"
            y="8"
            width="48"
            height="48"
            rx="4"
            fill="none"
            stroke="#FBF8F1"
            stroke-width="2.2"
          />
          <text
            x="32"
            y="44"
            font-family="serif"
            font-size="33"
            font-weight="700"
            text-anchor="middle"
            fill="#FBF8F1"
          >
            集
          </text>
        </svg>
        <div class="brand-titles">
          <h1 class="brand-title">集句 · Cento</h1>
          <span class="brand-subtitle">
            {{
              uiText(
                '全唐詩全宋詩集句尋對與評聯雅集',
                '全唐诗全宋诗集句寻对与评联雅集',
                script
              )
            }}
          </span>
        </div>
      </div>

      <div class="header-actions">
        <div
          v-if="serverStats"
          class="status-pill"
          :title="statusTooltipText"
          data-testid="server-status-pill"
        >
          <span class="status-dot" aria-hidden="true"></span>
          <span>
            {{
              serverStats.warmed_up
                ? uiText('唐宋詩庫就緒', '唐宋诗库就绪', script)
                : uiText('詩庫載入中', '诗库载入中', script)
            }}
          </span>
        </div>

        <!-- Canonical Traditional / Simplified Display Toggle -->
        <div
          class="segmented-control"
          role="group"
          :aria-label="uiText('正體與簡體視圖切換', '正体与简体视图切换', script)"
          data-testid="script-toggle"
        >
          <button
            type="button"
            class="seg-btn"
            :class="{ active: script === 'trad' }"
            :aria-pressed="script === 'trad'"
            data-testid="script-btn-trad"
            @click="setScript('trad')"
          >
            正體
          </button>
          <button
            type="button"
            class="seg-btn"
            :class="{ active: script === 'simp' }"
            :aria-pressed="script === 'simp'"
            data-testid="script-btn-simp"
            @click="setScript('simp')"
          >
            简体
          </button>
        </div>

        <!-- Quick Jump to Cento Basket -->
        <button
          type="button"
          class="header-btn"
          data-testid="header-basket-btn"
          @click="
            rightTab = 'basket';
            mobilePane = 'workbench'
          "
        >
          <span>{{ uiText('集句籃', '集句篮', script) }}</span>
          <span class="count-chip" data-testid="basket-count">{{ basketItems.length }}</span>
        </button>

        <!-- Light Rice-Paper / Dark Ink-Stone Theme Toggle -->
        <button
          type="button"
          class="header-btn"
          :aria-label="
            theme === 'dark'
              ? uiText('切換至宣紙淺色主題', '切换至宣纸浅色主题', script)
              : uiText('切換至硯墨深色主題', '切换至砚墨深色主题', script)
          "
          data-testid="theme-toggle"
          @click="toggleTheme"
        >
          <svg
            v-if="theme === 'light'"
            width="15"
            height="15"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            stroke-width="2"
            aria-hidden="true"
          >
            <path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z" />
          </svg>
          <svg
            v-else
            width="15"
            height="15"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            stroke-width="2"
            aria-hidden="true"
          >
            <circle cx="12" cy="12" r="5" />
            <path
              d="M12 1v2M12 21v2M4.22 4.22l1.42 1.42M18.36 18.36l1.42 1.42M1 12h2M21 12h2M4.22 19.78l1.42-1.42M18.36 5.64l1.42-1.42"
            />
          </svg>
          <span>{{ theme === 'light' ? uiText('硯墨', '砚墨', script) : uiText('宣紙', '宣纸', script) }}</span>
        </button>
      </div>
    </header>

    <!-- Main 3-Column Responsive Grid -->
    <div class="workbench-grid">
      <!-- LEFT COLUMN: Query Input, Verse Profile, Cento Filters & Preference Sliders -->
      <aside
        class="col-controls"
        :class="{ 'mobile-hidden': mobilePane !== 'controls' }"
        :aria-label="uiText('詩句輸入與集句偏好', '诗句输入与集句偏好', script)"
      >
        <!-- 1. Search Box & Presets -->
        <section class="panel-box">
          <h2 class="section-heading">
            <label for="cento-search-input">
              {{ uiText('出句尋對（五言 / 七言）', '出句寻对（五言 / 七言）', script) }}
            </label>
            <span
              v-if="inputValidation.charCount > 0"
              style="font-size: 0.75rem; color: var(--text-muted); font-weight: 500"
            >
              {{ inputValidation.charCount }} {{ uiText('字', '字', script) }}
            </span>
          </h2>

          <form class="search-input-row" @submit.prevent="submitSearchImmediate">
            <div class="verse-input-wrap">
              <input
                id="cento-search-input"
                type="text"
                class="verse-input"
                :value="queryInput"
                :placeholder="uiText('輸入五言或七言詩句…', '输入五言或七言诗句…', script)"
                autocomplete="off"
                data-testid="search-input"
                @input="handleQueryInput(($event.target as HTMLInputElement).value)"
              />
              <button
                v-if="queryInput"
                type="button"
                class="clear-input-btn"
                :aria-label="uiText('清空輸入', '清空输入', script)"
                @click="handleQueryInput('')"
              >
                ✕
              </button>
            </div>
            <button
              type="submit"
              class="primary-btn"
              data-testid="search-submit-btn"
            >
              {{ uiText('尋對', '寻对', script) }}
            </button>
          </form>

          <!-- Instant Client-Side Validation Prompt -->
          <div
            v-if="inputValidation.error"
            class="validation-msg"
            role="status"
            data-testid="search-validation-prompt"
          >
            {{ inputValidation.error }}
          </div>

          <div class="preset-group" :aria-label="uiText('示例名句', '示例名句', script)">
            <button
              v-for="preset in SEARCH_PRESETS"
              :key="preset.queryTrad"
              type="button"
              class="preset-pill"
              :title="script === 'trad' ? preset.hintTrad : preset.hintSimp"
              data-testid="search-preset-pill"
              @click="applySearchPreset(script === 'trad' ? preset.queryTrad : preset.querySimp)"
            >
              {{ script === 'trad' ? preset.queryTrad : preset.querySimp }}
            </button>
          </div>

          <!-- Persistent Recent Search History Strip -->
          <div
            v-if="searchHistory.length > 0"
            class="search-history-bar"
            data-testid="search-history-bar"
          >
            <div class="search-history-header">
              <span class="search-history-title">
                {{ uiText('最近尋對', '最近寻对', script) }}
              </span>
              <button
                type="button"
                class="history-clear-btn"
                data-testid="clear-search-history-btn"
                @click="clearSearchHistory"
              >
                {{ uiText('清空記錄', '清空记录', script) }}
              </button>
            </div>
            <div
              class="history-pill-list"
              :aria-label="uiText('最近尋對記錄', '最近寻对记录', script)"
            >
              <div
                v-for="item in searchHistory"
                :key="item.normTrad"
                class="history-pill-chip"
              >
                <button
                  type="button"
                  class="history-pill-main"
                  :title="script === 'trad' ? item.normTrad : item.normSimp"
                  data-testid="search-history-pill"
                  @click="applySearchHistory(item)"
                >
                  {{ script === 'trad' ? item.normTrad : item.normSimp }}
                </button>
                <button
                  type="button"
                  class="history-pill-remove"
                  :aria-label="
                    script === 'trad'
                      ? `移除記錄：${item.normTrad}`
                      : `移除记录：${item.normSimp}`
                  "
                  :title="uiText('移除此條記錄', '移除此条记录', script)"
                  data-testid="remove-search-history-pill"
                  @click.stop="removeSearchHistoryItem(item.normTrad)"
                >
                  ×
                </button>
              </div>
            </div>
          </div>
        </section>

        <!-- 2. Live Verse Profile Bar -->
        <section
          v-if="profileData"
          class="panel-box"
          data-testid="query-profile-bar"
        >
          <div class="profile-header-row">
            <span class="role-badge" data-testid="inferred-role-badge">
              {{ roleBadgeText }}
            </span>

            <span style="font-size: 0.76rem; color: var(--text-muted)">
              {{ formatMeterAndRhythm(profileData.length, profileData.rhythm_str, script) }}
            </span>

            <button
              v-if="profileData.can_flip_role"
              type="button"
              class="flip-role-btn"
              data-testid="flip-role-btn"
              @click="handleFlipRole"
            >
              {{ uiText('⇄ 改按平/仄尋對', '⇄ 改按平/仄寻对', script) }}
            </button>
          </div>

          <div
            v-if="profileCadenceBadge || profileSelfPairLabel"
            class="profile-cadence-row"
          >
            <span
              v-if="profileCadenceBadge"
              class="cadence-pill"
              :title="profileCadenceBadge.title"
              data-testid="profile-cadence-pill"
            >
              {{ profileCadenceBadge.label }}
            </span>
            <span
              v-if="profileSelfPairLabel"
              class="self-pair-badge"
              data-testid="profile-self-pair-badge"
            >
              {{ profileSelfPairLabel }}
            </span>
          </div>

          <div
            class="profile-mini-chars"
            :style="{ '--q-len': String(profileData.chars.length || 7) }"
          >
            <div
              v-for="ch in profileData.chars"
              :key="`pchar-${ch.index}`"
              class="profile-mini-cell"
              :class="{
                'cadence-break': profileCadenceBreaksSet.has(ch.index),
                'is-self-pair': profileSelfPairPosSet.has(ch.index),
              }"
              :title="`${script === 'trad' ? ch.char_trad : ch.char_simp}：${toneCharLabel(ch.tone, ch.tone_symbol)}聲 · ${script === 'trad' ? ch.upos_label_trad : ch.upos_label_simp}`"
            >
              <div class="profile-mini-hanzi">
                {{ script === 'trad' ? ch.char_trad : ch.char_simp }}
              </div>
              <div class="profile-mini-meta">
                {{ toneCharLabel(ch.tone, ch.tone_symbol) }}·{{
                  compactPosLabel(script === 'trad' ? ch.upos_label_trad : ch.upos_label_simp)
                }}
              </div>
            </div>
          </div>

          <!-- Word & Phrase Structure Capsules (e.g. 使君（名）· 家世（名）· 舊湖海（偏正）) -->
          <div
            v-if="profileWordCapsules.length > 0"
            class="word-capsule-bar"
            data-testid="profile-words-bar"
          >
            <template v-for="(cap, cIdx) in profileWordCapsules" :key="`pw-${cIdx}`">
              <span v-if="cIdx > 0" class="word-capsule-sep" aria-hidden="true">·</span>
              <span class="word-capsule" data-testid="profile-word-capsule">
                <span class="word-capsule-hanzi">{{ cap.text }}</span>
                <span class="word-capsule-tag">（{{ cap.tag }}）</span>
              </span>
            </template>
          </div>

          <div
            v-if="profileData.ambiguous_simp_notes && profileData.ambiguous_simp_notes.length > 0"
            class="ambig-note"
            data-testid="ambiguous-simp-hint"
          >
            <strong>{{ uiText('字義辨析：', '字义辨析：', script) }}</strong>
            <span>{{ profileData.ambiguous_simp_notes.join('；') }}</span>
          </div>
        </section>

        <!-- 3. Core Cento Filters -->
        <section class="panel-box">
          <h2 class="section-heading">
            <span>{{ uiText('集句範圍與篩選', '集句范围与筛选', script) }}</span>
          </h2>

          <div class="switch-row">
            <span id="lbl-cross-poem" class="switch-label">
              {{ uiText('僅看異篇集句（隱去原詩本聯）', '仅看异篇集句（隐去原诗本联）', script) }}
            </span>
            <button
              type="button"
              role="switch"
              class="switch-btn"
              :aria-checked="crossPoemOnly"
              aria-labelledby="lbl-cross-poem"
              data-testid="toggle-cross-poem"
              @click="crossPoemOnly = !crossPoemOnly"
            >
              <span class="switch-thumb" aria-hidden="true"></span>
            </button>
          </div>

          <div class="switch-row">
            <span id="lbl-fold-hz" class="switch-label">
              {{ uiText('折疊全句合掌病聯', '折叠全句合掌病联', script) }}
            </span>
            <button
              type="button"
              role="switch"
              class="switch-btn"
              :aria-checked="foldFullHezhang"
              aria-labelledby="lbl-fold-hz"
              data-testid="toggle-fold-hezhang"
              @click="foldFullHezhang = !foldFullHezhang"
            >
              <span class="switch-thumb" aria-hidden="true"></span>
            </button>
          </div>

          <!-- Dynasty Filter -->
          <div class="filter-subrow">
            <span class="filter-label">{{ uiText('朝代', '朝代', script) }}</span>
            <div class="pill-choice-group" role="group" :aria-label="uiText('朝代篩選', '朝代筛选', script)">
              <button
                v-for="dyn in (['all', '唐', '宋'] as DynastyFilter[])"
                :key="dyn"
                type="button"
                class="choice-pill"
                :class="{ active: dynastyFilter === dyn }"
                :data-testid="`dynasty-filter-${dyn}`"
                @click="dynastyFilter = dyn"
              >
                {{ dyn === 'all' ? uiText('唐宋全集', '唐宋全集', script) : `${dyn}${uiText('詩', '诗', script)}` }}
              </button>
            </div>
          </div>

          <!-- Tonal Tier Filter -->
          <div class="filter-subrow">
            <span class="filter-label">{{ uiText('格律', '格律', script) }}</span>
            <div class="pill-choice-group" role="group" :aria-label="uiText('平仄格律篩選', '平仄格律筛选', script)">
              <button
                v-for="tr in (['all', 'T0', 'T1', 'T2', 'T3'] as const)"
                :key="tr"
                type="button"
                class="choice-pill"
                :class="{ active: tierFilter === tr }"
                :title="tr === 'all' ? uiText('不限平仄寬嚴', '不限平仄宽严', script) : formatTierTitle(tr, script)"
                :data-testid="`tier-filter-${tr}`"
                @click="tierFilter = tr"
              >
                {{ tr === 'all' ? uiText('不限', '不限', script) : formatTierLabel(tr, script) }}
              </button>
            </div>
          </div>
        </section>

        <!-- 4. 3 Poetic Preference Sliders -->
        <section class="panel-box" data-testid="sliders-panel">
          <h2 class="section-heading">
            <span>{{ uiText('對仗偏好調節', '对仗偏好调节', script) }}</span>
            <button
              type="button"
              class="secondary-btn"
              style="padding: 2px 8px; font-size: 0.75rem"
              data-testid="reset-weights-btn"
              @click="resetSlidersToDefault"
            >
              {{ uiText('恢復默認', '恢复默认', script) }}
            </button>
          </h2>

          <div class="slider-item">
            <div class="slider-label-row">
              <label for="slider-alpha">
                {{ uiText('對仗工寬', '对仗工宽', script) }}
              </label>
              <span class="slider-value" data-testid="val-alpha">
                {{ describeAlphaSlider(alpha, script) }}
              </span>
            </div>
            <input
              id="slider-alpha"
              v-model.number="alpha"
              type="range"
              class="range-input"
              min="0"
              max="1"
              step="0.01"
              data-testid="slider-alpha"
            />
            <div class="slider-hints">
              <span>{{ uiText('重句法寬對', '重句法宽对', script) }}</span>
              <span>{{ uiText('重名物工對', '重名物工对', script) }}</span>
            </div>
          </div>

          <div class="slider-item">
            <div class="slider-label-row">
              <label for="slider-wt">
                {{ uiText('平仄寬嚴', '平仄宽严', script) }}
              </label>
              <span class="slider-value" data-testid="val-wt">
                {{ describeToneSlider(wt, script) }}
              </span>
            </div>
            <input
              id="slider-wt"
              v-model.number="wt"
              type="range"
              class="range-input"
              min="0"
              max="2"
              step="0.05"
              data-testid="slider-wt"
            />
            <div class="slider-hints">
              <span>{{ uiText('古風不拘平仄', '古风不拘平仄', script) }}</span>
              <span>{{ uiText('近體嚴守格律', '近体严守格律', script) }}</span>
            </div>
          </div>

          <div class="slider-item">
            <div class="slider-label-row">
              <label for="slider-wd">
                {{ uiText('避忌合掌重字', '避忌合掌重字', script) }}
              </label>
              <span class="slider-value" data-testid="val-wd">
                {{ describeDefectSlider(wd, script) }}
              </span>
            </div>
            <input
              id="slider-wd"
              v-model.number="wd"
              type="range"
              class="range-input"
              min="0"
              max="2"
              step="0.05"
              data-testid="slider-wd"
            />
            <div class="slider-hints">
              <span>{{ uiText('寬容意近重字', '宽容意近重字', script) }}</span>
              <span>{{ uiText('嚴避合掌重字', '严避合掌重字', script) }}</span>
            </div>
          </div>
        </section>
      </aside>

      <!-- CENTER COLUMN: Streaming Couplet Feed -->
      <main
        ref="feedScrollRef"
        class="col-feed"
        :class="{ 'mobile-hidden': mobilePane !== 'feed' }"
        :aria-label="uiText('集句候選結果流', '集句候选结果流', script)"
      >
        <!-- Sticky Clean Literary Summary Bar (Zero Engineering Telemetry) -->
        <div v-if="streamStage !== 'idle'" class="feed-toolbar" data-testid="feed-status-bar">
          <div style="display: flex; align-items: center; gap: 8px; min-width: 0; overflow: hidden">
            <strong v-if="searching && rawCandidates.length === 0" style="color: var(--text-primary)">
              {{
                recallData
                  ? uiText(`已初選 ${recallData.count} 句，正在品評工拙…`, `已初选 ${recallData.count} 句，正在品评工拙…`, script)
                  : uiText('正在尋覓唐宋佳對…', '正在寻觅唐宋佳对…', script)
              }}
            </strong>
            <template v-else-if="filteredPartition.main.length > 0">
              <strong style="color: var(--text-primary)">
                {{
                  uiText(
                    `覓得佳對 ${filteredPartition.main.length} 副`,
                    `觅得佳对 ${filteredPartition.main.length} 副`,
                    script
                  )
                }}
              </strong>
              <span
                v-if="filteredPartition.hiddenSamePoemCount > 0"
                style="color: var(--text-muted); font-size: 0.77rem"
              >
                · {{
                  uiText(
                    `已隱原詩本聯 ${filteredPartition.hiddenSamePoemCount} 副`,
                    `已隐原诗本联 ${filteredPartition.hiddenSamePoemCount} 副`,
                    script
                  )
                }}
              </span>
            </template>
            <span v-if="degradedMode" class="poetic-badge badge-suspect" data-testid="degraded-badge">
              {{ uiText('簡速評定', '简速评定', script) }}
            </span>
          </div>

          <div
            style="display: flex; align-items: center; gap: 6px; flex-shrink: 0"
          >
            <button
              v-if="endorsedCount > 0 || endorsedOnly"
              type="button"
              class="endorsed-filter-pill"
              :class="{ active: endorsedOnly }"
              :aria-pressed="endorsedOnly"
              data-testid="toggle-endorsed-only-btn"
              @click="toggleEndorsedOnly"
            >
              {{
                uiText(
                  `★ 只看已標佳對 (${endorsedCount})`,
                  `★ 只看已标佳对 (${endorsedCount})`,
                  script
                )
              }}
            </button>
            <button
              v-if="!endorsedOnly && endorsedCount > 0"
              type="button"
              class="fb-btn"
              :title="uiText('定位至已標記之佳對（即使排在第 30 名之後亦可直達）', '定位至已标记之佳对（即使排在第 30 名之后亦可直达）', script)"
              data-testid="jump-to-endorsed-btn"
              @click="jumpToEndorsedCandidate"
            >
              {{ uiText('定位至已標佳對', '定位至已标佳对', script) }}
            </button>
            <span
              v-if="filteredPartition.main.length > 0"
              style="font-size: 0.78rem; color: var(--text-secondary)"
            >
              {{
                endorsedOnly
                  ? uiText(`已篩出佳對 ${visibleCandidates.length} 副`, `已筛出佳对 ${visibleCandidates.length} 副`, script)
                  : visibleCandidates.length < filteredPartition.main.length
                    ? uiText(`展示前 ${visibleCandidates.length} 副`, `展示前 ${visibleCandidates.length} 副`, script)
                    : uiText(`已展示全部 ${visibleCandidates.length} 副`, `已展示全部 ${visibleCandidates.length} 副`, script)
              }}
            </span>
          </div>
        </div>

        <!-- Error Banner -->
        <div
          v-if="searchError"
          class="validation-msg feed-welcome-spacer"
          role="alert"
          data-testid="search-error-banner"
        >
          {{ searchError }}
        </div>

        <!-- Canonical Origin Poem Couplet Reference Card (Always visible even when Cross-Poem filter is ON!) -->
        <div
          v-if="streamStage === 'rerank' && primaryOriginCouplet"
          class="origin-reference-card"
          :class="{ 'is-non-parallel': !isPrimaryOriginParallel }"
          :data-origin-parallel="isPrimaryOriginParallel ? 'true' : 'false'"
          data-testid="origin-couplet-card"
        >
          <div class="origin-ref-header">
            <span>
              <strong>
                {{
                  isPrimaryOriginParallel
                    ? uiText('原詩本聯參照', '原诗本联参照', script)
                    : uiText(
                        '原詩本聯（散行非對仗 · 僅供出處參照）',
                        '原诗本联（散行非对仗 · 仅供出处参照）',
                        script
                      )
                }}
              </strong>
              · [{{ normalizeDynastyLabel(primaryOriginCouplet.dynasty, script) }}]
              {{
                script === 'trad'
                  ? primaryOriginCouplet.author
                  : primaryOriginCouplet.author_simp || primaryOriginCouplet.author
              }}《{{
                script === 'trad'
                  ? primaryOriginCouplet.title
                  : primaryOriginCouplet.title_simp || primaryOriginCouplet.title
              }}》
            </span>
            <div v-if="isPrimaryOriginParallel" style="display: flex; align-items: center; gap: 5px">
              <span
                v-for="st in primaryOriginCouplet.styles"
                :key="`ost-${st}`"
                class="poetic-badge badge-style"
              >
                {{ formatPoeticTag(st, script) }}
              </span>
              <span class="poetic-badge badge-tier">
                {{ formatTierLabel(primaryOriginCouplet.tier, script) }}
              </span>
              <span style="font-weight: 700" data-testid="origin-couplet-score">
                {{ formatScorePoints(primaryOriginCouplet.live_score) }} {{ uiText('分', '分', script) }}
              </span>
            </div>
            <div v-else style="display: flex; align-items: center; gap: 5px">
              <span
                class="poetic-badge badge-prose-ref"
                data-testid="origin-non-parallel-badge"
              >
                {{ uiText('散行非對仗', '散行非对仗', script) }}
              </span>
            </div>
          </div>
          <div class="origin-ref-couplet">
            <span>
              {{
                script === 'trad'
                  ? primaryOriginCouplet.up_text_trad
                  : primaryOriginCouplet.up_text_simp
              }}，{{
                script === 'trad'
                  ? primaryOriginCouplet.down_text_trad
                  : primaryOriginCouplet.down_text_simp
              }}。
            </span>
            <button
              type="button"
              class="secondary-btn"
              style="padding: 3px 10px; font-size: 0.76rem"
              data-testid="inspect-origin-couplet-btn"
              @click="selectCandidateCard(primaryOriginCouplet)"
            >
              {{ uiText('賞析原聯', '赏析原联', script) }}
            </button>
          </div>
        </div>

        <!-- Repetition Topology Conservation Notice & Strict Toggle -->
        <div
          v-if="streamStage === 'rerank' && topoSummary && topoSummary.has_query_topo"
          class="poetic-notice-strip"
          data-testid="topo-summary-banner"
        >
          <span>{{ script === 'trad' ? topoSummary.note_trad : topoSummary.note_simp }}</span>
          <button
            type="button"
            class="secondary-btn"
            style="padding: 3px 9px; font-size: 0.75rem; flex-shrink: 0"
            data-testid="toggle-strict-topo-btn"
            @click="handleToggleStrictTopo"
          >
            {{
              strictTopoOnly
                ? uiText('顯示全部候選', '显示全部候选', script)
                : uiText('僅看同格複字句', '仅看同格复字句', script)
            }}
          </button>
        </div>

        <!-- Active Interactive Poetic Feedback Banner -->
        <div
          v-if="streamStage === 'rerank' && feedbackSummary && feedbackSummary.active"
          class="poetic-notice-strip"
          data-testid="feedback-active-bar"
        >
          <div style="display: flex; flex-direction: column; gap: 4px; flex: 1; min-width: 0">
            <span>
              {{
                uiText(
                  `已循你的評聯偏好重尋詩庫（佳對標尺 ${feedbackSummary.positive_count} · 避忌失對 ${feedbackSummary.negative_count}）`,
                  `已循你的评联偏好重寻诗库（佳对标尺 ${feedbackSummary.positive_count} · 避忌失对 ${feedbackSummary.negative_count}）`,
                  script
                )
              }}
            </span>
            <div
              v-if="showDismissedList && feedbackSummary.dismissed_items.length > 0"
              style="display: flex; flex-wrap: wrap; gap: 6px; margin-top: 2px"
            >
              <button
                v-for="dm in feedbackSummary.dismissed_items"
                :key="`dm-${dm.line_id}`"
                type="button"
                class="fb-btn"
                :title="uiText('點擊撤銷此條失對標記', '点击撤销此条失对标记', script)"
                @click="handleUndoDismissedItem(dm.line_id, dm.text_trad)"
              >
                ✕ {{ script === 'trad' ? dm.text_trad : dm.text_simp || dm.text_trad }}（{{ script === 'trad' ? dm.reason_label_trad : dm.reason_label_simp }}）
              </button>
            </div>
          </div>
          <div style="display: flex; align-items: center; gap: 6px; flex-shrink: 0">
            <button
              v-if="feedbackSummary.dismissed_items.length > 0"
              type="button"
              class="fb-btn"
              @click="showDismissedList = !showDismissedList"
            >
              {{
                showDismissedList
                  ? uiText('收起已隱', '收起已隐', script)
                  : uiText(`查看已隱 (${feedbackSummary.dismissed_items.length})`, `查看已隐 (${feedbackSummary.dismissed_items.length})`, script)
              }}
            </button>
            <button
              type="button"
              class="secondary-btn"
              style="padding: 3px 9px; font-size: 0.75rem"
              data-testid="reset-feedback-btn"
              @click="handleResetAllFeedback"
            >
              {{ uiText('重置偏好', '重置偏好', script) }}
            </button>
          </div>
        </div>

        <!-- Idle Scholarly Welcome Guide -->
        <div
          v-if="streamStage === 'idle' && !searching"
          class="panel-box feed-welcome-spacer"
          style="padding: 22px 20px"
          data-testid="welcome-guide"
        >
          <h2 style="margin: 0 0 8px; font-family: var(--font-serif); font-size: 1.2rem">
            {{ uiText('集古人之成句，合今日之新聯', '集古人之成句，合今日之新联', script) }}
          </h2>
          <p style="margin: 0 0 14px; font-size: 0.88rem; color: var(--text-secondary); line-height: 1.68">
            {{
              uiText(
                '收錄《全唐詩》《全宋詩》三十萬首、逾二百五十萬五七言詩句。依《平水韻》古音辨析平仄，循古漢語詞性與名物義類尋覓佳對，兼顧對仗工拙、聲律寬嚴與合掌重字之辨。輸入任一詩句，即可跨篇集句成聯。',
                '收录《全唐诗》《全宋诗》三十万首、逾二百五十万五七言诗句。依《平水韵》古音辨析平仄，循古汉语词性与名物义类寻觅佳对，兼顾对仗工拙、声律宽严与合掌重字之辨。输入任一诗句，即可跨篇集句成联。',
                script
              )
            }}
          </p>
          <div class="preset-group">
            <button
              v-for="preset in SEARCH_PRESETS"
              :key="`hero-${preset.queryTrad}`"
              type="button"
              class="preset-pill"
              style="padding: 5px 12px; font-size: 0.9rem"
              @click="applySearchPreset(script === 'trad' ? preset.queryTrad : preset.querySimp)"
            >
              {{ script === 'trad' ? preset.queryTrad : preset.querySimp }}
              <span style="font-family: var(--font-sans); font-size: 0.75rem; color: var(--text-muted); margin-left: 4px">
                · {{ script === 'trad' ? preset.hintTrad : preset.hintSimp }}
              </span>
            </button>
          </div>
        </div>

        <!-- Zero-CLS Skeleton Placeholders -->
        <div
          v-else-if="searching && rawCandidates.length === 0"
          class="candidate-list"
          aria-busy="true"
          data-testid="feed-skeleton"
        >
          <div v-for="n in 4" :key="`sk-${n}`" class="skeleton-card">
            <div class="skeleton-bar" style="width: 45%"></div>
            <div class="skeleton-grid-box"></div>
            <div class="skeleton-bar" style="width: 60%"></div>
          </div>
        </div>

        <!-- Candidate Cards Feed -->
        <div v-else class="candidate-list" data-testid="candidate-list">
          <CandidateCard
            v-for="(cand, idx) in visibleCandidates"
            :key="cand.line_id"
            v-memo="[
              idx,
              cand.line_id,
              cand.live_score,
              cand.feedback_verdict,
              cand.defects.length,
              feedbackPending,
              script,
              selectedLineId === cand.line_id,
              isCandidateInBasket(cand),
            ]"
            :candidate="cand"
            :rank="idx + 1"
            :script="script"
            :selected="selectedLineId === cand.line_id"
            :in-basket="isCandidateInBasket(cand)"
            :feedback-pending="feedbackPending"
            @select="selectCandidateCard"
            @toggle-basket="(c) => toggleCandidateBasket(c, c.live_score, 'search')"
            @feedback="handleCardFeedback"
          />

          <div
            v-if="filteredPartition.main.length === 0 && !searching && !searchError"
            class="panel-box"
            style="text-align: center; color: var(--text-secondary)"
          >
            {{
              uiText(
                '當前篩選條件下暫無匹配詩句，可放寬朝代、格律篩選或展開折疊項。',
                '当前筛选条件下暂无匹配诗句，可放宽朝代、格律筛选或展开折叠项。',
                script
              )
            }}
          </div>

          <!-- Expand All Top-100 Button -->
          <button
            v-if="!showAll100 && !endorsedOnly && filteredPartition.main.length > 30"
            type="button"
            class="secondary-btn"
            style="align-self: center; padding: 8px 20px; margin-top: 4px"
            data-testid="expand-all-btn"
            @click="showAll100 = true"
          >
            {{
              uiText(
                `展開全部 ${filteredPartition.main.length} 副佳對`,
                `展开全部 ${filteredPartition.main.length} 副佳对`,
                script
              )
            }}
          </button>

          <!-- Folded Full-Hezhang Notice -->
          <button
            v-if="foldFullHezhang && !endorsedOnly && filteredPartition.foldedHezhang.length > 0"
            type="button"
            class="secondary-btn"
            style="align-self: stretch; color: var(--badge-defect-fg); border-style: dashed"
            data-testid="unfold-hezhang-banner"
            @click="foldFullHezhang = false"
          >
            {{
              uiText(
                `已折疊沉底 ${filteredPartition.foldedHezhang.length} 副「全句合掌」病聯 — 點擊展開查看`,
                `已折叠沉底 ${filteredPartition.foldedHezhang.length} 副“全句合掌”病联 — 点击展开查看`,
                script
              )
            }}
          </button>
        </div>

        <!-- Floating Zero-CLS Undo Toast for Poetic Feedback -->
        <div
          v-if="feedbackToast"
          class="feedback-undo-toast"
          role="status"
          data-testid="feedback-undo-toast"
        >
          <span>{{ feedbackToastMessage }}</span>
          <div style="display: inline-flex; align-items: center; gap: 6px; flex-shrink: 0">
            <button
              type="button"
              class="secondary-btn"
              style="padding: 2px 9px; font-size: 0.75rem"
              :disabled="feedbackPending"
              data-testid="feedback-undo-btn"
              @click="handleUndoFeedbackToast"
            >
              {{ uiText('撤銷', '撤销', script) }}
            </button>
            <button
              type="button"
              class="history-clear-btn"
              :aria-label="uiText('關閉提示', '关闭提示', script)"
              @click="clearFeedbackToast"
            >
              ✕
            </button>
          </div>
        </div>
      </main>

      <!-- RIGHT COLUMN: 3 Tabs (逐字詳解 | 自由評聯 | 集句籃) -->
      <section
        ref="workbenchScrollRef"
        class="col-workbench"
        :class="{ 'mobile-hidden': mobilePane !== 'workbench' }"
        :aria-label="uiText('評聯解析與集句籃', '评联解析与集句篮', script)"
      >
        <div class="tab-bar" role="tablist">
          <button
            id="tab-btn-inspect"
            type="button"
            role="tab"
            class="tab-btn"
            :aria-selected="rightTab === 'inspect'"
            aria-controls="tabpanel-inspect"
            data-testid="tab-inspect"
            @click="rightTab = 'inspect'"
          >
            {{ uiText('逐字詳解', '逐字详解', script) }}
          </button>

          <button
            id="tab-btn-explain"
            type="button"
            role="tab"
            class="tab-btn"
            :aria-selected="rightTab === 'explain'"
            aria-controls="tabpanel-explain"
            data-testid="tab-explain"
            @click="rightTab = 'explain'"
          >
            {{ uiText('自由評聯', '自由评联', script) }}
          </button>

          <button
            id="tab-btn-basket"
            type="button"
            role="tab"
            class="tab-btn"
            :aria-selected="rightTab === 'basket'"
            aria-controls="tabpanel-basket"
            data-testid="tab-basket"
            @click="rightTab = 'basket'"
          >
            <span>{{ uiText('集句籃', '集句篮', script) }}</span>
            <span v-if="basketItems.length > 0" class="count-chip">{{ basketItems.length }}</span>
          </button>
        </div>

        <div
          v-show="rightTab === 'inspect'"
          id="tabpanel-inspect"
          role="tabpanel"
          aria-labelledby="tab-btn-inspect"
        >
          <InspectorPanel
            :candidate="selectedCandidate"
            :query-profile="profileData"
            :script="script"
            :alpha="alpha"
            :wt="wt"
            :wd="wd"
            :wb="wb"
            :in-basket="selectedCandidate ? isCandidateInBasket(selectedCandidate) : false"
            @toggle-basket="(c) => toggleCandidateBasket(c, c.live_score, 'search')"
            @send-to-explain="sendCandidateToExplain"
          />
        </div>

        <div
          v-show="rightTab === 'explain'"
          id="tabpanel-explain"
          role="tabpanel"
          aria-labelledby="tab-btn-explain"
        >
          <FreeEvaluatorPanel
            :script="script"
            :alpha="alpha"
            :wt="wt"
            :wd="wd"
            :wb="wb"
            :seed-pair="explainSeedPair"
            :is-saved-fn="isPairInBasket"
            @save-to-basket="(c, score) => toggleCandidateBasket(c, score, 'explain')"
          />
        </div>

        <div
          v-show="rightTab === 'basket'"
          id="tabpanel-basket"
          role="tabpanel"
          aria-labelledby="tab-btn-basket"
        >
          <BasketPanel
            :items="basketItems"
            :script="script"
            @update-note="updateBasketNote"
            @remove-item="removeBasketItem"
            @clear-all="clearBasket"
          />
        </div>
      </section>
    </div>

    <!-- Mobile Responsive Bottom Switcher -->
    <nav class="mobile-nav" :aria-label="uiText('欄位切換', '栏位切换', script)">
      <button
        type="button"
        class="mobile-nav-btn"
        :class="{ active: mobilePane === 'controls' }"
        @click="mobilePane = 'controls'"
      >
        {{ uiText('尋對偏好', '寻对偏好', script) }}
      </button>
      <button
        type="button"
        class="mobile-nav-btn"
        :class="{ active: mobilePane === 'feed' }"
        @click="mobilePane = 'feed'"
      >
        {{ uiText('集句結果', '集句结果', script) }}
      </button>
      <button
        type="button"
        class="mobile-nav-btn"
        :class="{ active: mobilePane === 'workbench' }"
        @click="mobilePane = 'workbench'"
      >
        {{ uiText('詳解評聯', '详解评联', script) }}
      </button>
    </nav>
  </div>
</template>
