<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, shallowRef, watch } from 'vue'
import BasketPanel from './components/BasketPanel.vue'
import CandidateCard from './components/CandidateCard.vue'
import FreeEvaluatorPanel from './components/FreeEvaluatorPanel.vue'
import InspectorPanel from './components/InspectorPanel.vue'
import type {
  BasketItem,
  DynastyFilter,
  HealthzResponse,
  MobilePane,
  ProfileEvent,
  RankedCandidate,
  RecallEvent,
  RightTab,
  ScoredCandidate,
  ScriptMode,
  ThemeMode,
  TierId,
  WeightsConfig,
} from './types'
import { fetchStats, fetchWeights, streamSearch } from './utils/api'
import {
  buildBasketId,
  createBasketItemFromCandidate,
  loadBasketFromStorage,
  saveBasketToStorage,
} from './utils/exportBasket'
import {
  DEFAULT_WEIGHTS,
  isFullHezhang,
  matchesDynastyFilter,
  rerankCandidatesInMemory,
  SEARCH_PRESETS,
  uiText,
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

function setScript(mode: ScriptMode): void {
  script.value = mode
  document.documentElement.lang = mode === 'trad' ? 'zh-Hant' : 'zh-Hans'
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

// Calibration Weights & 3 Live Rerank Sliders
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

// Query & SSE Stream State
const queryInput = ref('')
const flipRole = ref(false)
const searching = ref(false)
const streamStage = ref<'idle' | 'profile' | 'recall' | 'rerank' | 'error'>('idle')
const searchError = ref<string | null>(null)

const profileData = shallowRef<ProfileEvent | null>(null)
const recallData = shallowRef<RecallEvent | null>(null)
const rawCandidates = shallowRef<ScoredCandidate[]>([])
const degradedMode = ref(false)
const rerankLatencyMs = ref<number | null>(null)
const localRerankMs = ref<number>(0)

// Core Cento Filters (both ON by default per §8.3)
const crossPoemOnly = ref(true)
const foldFullHezhang = ref(true)
const dynastyFilter = ref<DynastyFilter>('all')
const tierFilter = ref<'all' | TierId>('all')
const showAll100 = ref(false)

// Selection & Right Workbench
const selectedLineId = ref<number | null>(null)
const explainSeedPair = ref<{ up: string; down: string; nonce: number } | null>(null)
const serverStats = shallowRef<HealthzResponse | null>(null)

// Basket State (LocalStorage-backed)
const basketItems = ref<BasketItem[]>(loadBasketFromStorage())
const basketIdSet = computed(() => new Set(basketItems.value.map((b) => b.id)))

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

async function executeSearch(cleanedQuery: string, flip: boolean): Promise<void> {
  cancelPendingSearch()
  lastExecutedKey = `${cleanedQuery}__${flip ? '1' : '0'}`
  searchError.value = null
  searching.value = true
  streamStage.value = 'profile'
  showAll100.value = false
  rawCandidates.value = []
  recallData.value = null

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
        },
        onRecall(ev) {
          if (controller.signal.aborted) return
          recallData.value = ev
          streamStage.value = 'recall'
        },
        onRerank(ev) {
          if (controller.signal.aborted) return
          degradedMode.value = Boolean(ev.degraded)
          rerankLatencyMs.value = ev.latency_ms
          if (ev.weights && typeof ev.weights.w_b === 'number') {
            wb.value = ev.weights.w_b
          }
          rawCandidates.value = ev.candidates || []
          streamStage.value = 'rerank'
        },
      },
      controller.signal
    )
  } catch (err) {
    if (controller.signal.aborted) return
    streamStage.value = 'error'
    searchError.value =
      err instanceof Error ? err.message : uiText('檢索服務連接異常', '检索服务连接异常', script.value)
  } finally {
    if (activeSearchAbort === controller) {
      searching.value = false
      activeSearchAbort = null
    }
  }
}

function handleQueryInput(raw: string): void {
  queryInput.value = raw
  flipRole.value = false
  searchError.value = null

  if (debounceTimer !== null) {
    clearTimeout(debounceTimer)
    debounceTimer = null
  }
  if (activeSearchAbort) {
    activeSearchAbort.abort()
    activeSearchAbort = null
    searching.value = false
  }

  const check = validateVerseInput(raw, script.value)
  if (!check.valid) {
    return
  }

  debounceTimer = setTimeout(() => {
    debounceTimer = null
    const key = `${check.cleaned}__0`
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
  queryInput.value = verse
  flipRole.value = false
  void executeSearch(verse, false)
}

function handleFlipRole(): void {
  const check = validateVerseInput(queryInput.value, script.value)
  if (!check.valid) return
  flipRole.value = !flipRole.value
  void executeSearch(check.cleaned, flipRole.value)
}

// <5ms Pure In-Memory Local Rerank over Top-100 (Zero Network Requests!)
const allRankedCandidates = computed<RankedCandidate[]>(() => {
  const list = rawCandidates.value
  if (list.length === 0) return []
  const t0 = performance.now()
  const ranked = rerankCandidatesInMemory(list, alpha.value, wt.value, wd.value, wb.value)
  localRerankMs.value = Number((performance.now() - t0).toFixed(2))
  return ranked
})

const filteredPartition = computed(() => {
  const main: RankedCandidate[] = []
  const foldedHezhang: RankedCandidate[] = []
  let hiddenSamePoemCount = 0

  for (const c of allRankedCandidates.value) {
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
  return showAll100.value ? list : list.slice(0, 30)
})

// Keep selected candidate synchronized cleanly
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

const selectedCandidate = computed<RankedCandidate | null>(() => {
  if (selectedLineId.value === null) return null
  return (
    allRankedCandidates.value.find((c) => c.line_id === selectedLineId.value) || null
  )
})

function selectCandidateCard(c: RankedCandidate): void {
  selectedLineId.value = c.line_id
  rightTab.value = 'inspect'
  mobilePane.value = 'workbench'
}

function sendCandidateToExplain(up: string, down: string): void {
  explainSeedPair.value = { up, down, nonce: Date.now() }
  rightTab.value = 'explain'
  mobilePane.value = 'workbench'
}

const roleBadgeText = computed(() => {
  const p = profileData.value
  if (!p) return ''
  if (p.inferred_role === 'up') {
    return uiText('仄尾 → 求下聯', '仄尾 → 求下联', script.value)
  }
  return uiText('平尾 → 求上聯', '平尾 → 求上联', script.value)
})

onMounted(() => {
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
      // Offline / pre-warmup safe fallback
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
                '全唐詩全宋詩對偶變換集句檢索與逐字評聯系統',
                '全唐诗全宋诗对偶变换集句检索与逐字评联系统',
                script
              )
            }}
          </span>
        </div>
      </div>

      <div class="header-actions">
        <div v-if="serverStats" class="status-pill" data-testid="server-status-pill">
          <span class="status-dot" aria-hidden="true"></span>
          <span>
            {{
              serverStats.warmed_up
                ? uiText('四分桶就緒', '四分桶就绪', script)
                : uiText('索引預熱中', '索引预热中', script)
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
      <!-- LEFT COLUMN: Query Input, Live Profile, Cento Filters & 3 Local Rerank Sliders -->
      <aside
        class="col-controls"
        :class="{ 'mobile-hidden': mobilePane !== 'controls' }"
        :aria-label="uiText('檢索輸入與集句調控', '检索输入与集句调控', script)"
      >
        <!-- 1. Search Box & Presets -->
        <section class="panel-box">
          <h2 class="section-heading">
            <label for="cento-search-input">
              {{ uiText('詩句檢索（五言 / 七言）', '诗句检索（五言 / 七言）', script) }}
            </label>
            <span
              v-if="inputValidation.charCount > 0"
              style="font-family: var(--font-mono); font-size: 0.75rem; color: var(--text-muted)"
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
                :placeholder="uiText('輸入五/七言詩句，如：天馬來出月支窟', '输入五/七言诗句，如：天马来出月支窟', script)"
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
              {{ uiText('檢索', '检索', script) }}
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

          <div class="preset-group" :aria-label="uiText('典範查詢錨點', '典范查询锚点', script)">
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
        </section>

        <!-- 2. Live Query Profile Bar (SSE event: profile) -->
        <section
          v-if="profileData"
          class="panel-box"
          data-testid="query-profile-bar"
        >
          <div class="profile-header-row">
            <span class="role-badge" data-testid="inferred-role-badge">
              {{ roleBadgeText }}
            </span>

            <span style="font-family: var(--font-mono); font-size: 0.74rem; color: var(--text-muted)">
              {{ profileData.target_bucket }} · {{ profileData.rhythm_str }}
            </span>

            <button
              v-if="profileData.can_flip_role"
              type="button"
              class="flip-role-btn"
              data-testid="flip-role-btn"
              @click="handleFlipRole"
            >
              {{ uiText('⇄ 切換平/仄角色', '⇄ 切换平/仄角色', script) }}
            </button>
          </div>

          <div class="profile-mini-chars">
            <div
              v-for="ch in profileData.chars"
              :key="`pchar-${ch.index}`"
              class="profile-mini-cell"
            >
              <div class="profile-mini-hanzi">
                {{ script === 'trad' ? ch.char_trad : ch.char_simp }}
              </div>
              <div class="profile-mini-meta">
                {{ ch.tone_symbol }} {{ script === 'trad' ? ch.upos_label_trad : ch.upos_label_simp }}
              </div>
            </div>
          </div>

          <div
            v-if="profileData.ambiguous_simp_notes && profileData.ambiguous_simp_notes.length > 0"
            class="ambig-note"
            data-testid="ambiguous-simp-hint"
          >
            <strong>{{ uiText('正體消歧：', '正体消歧：', script) }}</strong>
            <span>{{ profileData.ambiguous_simp_notes.join('；') }}</span>
          </div>
        </section>

        <!-- 3. Core Cento Filters -->
        <section class="panel-box">
          <h2 class="section-heading">
            <span>{{ uiText('集句過濾與範圍', '集句过滤与范围', script) }}</span>
          </h2>

          <div class="switch-row">
            <span id="lbl-cross-poem" class="switch-label">
              {{ uiText('僅看異篇集句（隱藏同詩原配）', '仅看异篇集句（隐藏同诗原配）', script) }}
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
              {{ uiText('折疊全句合掌', '折叠全句合掌', script) }}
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
                {{ dyn === 'all' ? uiText('全部', '全部', script) : dyn }}
              </button>
            </div>
          </div>

          <!-- Tier Filter -->
          <div class="filter-subrow">
            <span class="filter-label">{{ uiText('檔位', '档位', script) }}</span>
            <div class="pill-choice-group" role="group" :aria-label="uiText('聲律檔位篩選', '声律档位筛选', script)">
              <button
                v-for="tr in (['all', 'T0', 'T1', 'T2', 'T3'] as const)"
                :key="tr"
                type="button"
                class="choice-pill"
                :class="{ active: tierFilter === tr }"
                :data-testid="`tier-filter-${tr}`"
                @click="tierFilter = tr"
              >
                {{ tr === 'all' ? uiText('全部', '全部', script) : tr }}
              </button>
            </div>
          </div>
        </section>

        <!-- 4. 3 Live Local Rerank Sliders (<5ms In-Memory, 0 Network Calls) -->
        <section class="panel-box" data-testid="sliders-panel">
          <h2 class="section-heading">
            <span>{{ uiText('實時重排權重', '实时重排权重', script) }}</span>
            <button
              type="button"
              class="secondary-btn"
              style="padding: 2px 8px; font-size: 0.75rem"
              data-testid="reset-weights-btn"
              @click="resetSlidersToDefault"
            >
              {{ uiText('重置校準默認', '重置校准默认', script) }}
            </button>
          </h2>

          <div class="slider-item">
            <div class="slider-label-row">
              <label for="slider-alpha">
                {{ uiText('義類嚴寬 α', '义类严宽 α', script) }}
              </label>
              <span class="slider-value" data-testid="val-alpha">{{ alpha.toFixed(2) }}</span>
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
              <span>{{ uiText('0.00 寬對骨架', '0.00 宽对骨架', script) }}</span>
              <span>{{ uiText('1.00 嚴密工對', '1.00 严密工对', script) }}</span>
            </div>
          </div>

          <div class="slider-item">
            <div class="slider-label-row">
              <label for="slider-wt">
                {{ uiText('聲律約束 w_t', '声律约束 w_t', script) }}
              </label>
              <span class="slider-value" data-testid="val-wt">{{ wt.toFixed(2) }}</span>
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
              <span>{{ uiText('0.00 古風不拘', '0.00 古风不拘', script) }}</span>
              <span>{{ uiText('2.00 近體嚴律', '2.00 近体严律', script) }}</span>
            </div>
          </div>

          <div class="slider-item">
            <div class="slider-label-row">
              <label for="slider-wd">
                {{ uiText('疵病懲罰 w_d', '疵病惩罚 w_d', script) }}
              </label>
              <span class="slider-value" data-testid="val-wd">{{ wd.toFixed(2) }}</span>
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
              <span>{{ uiText('0.00 寬容瑕疵', '0.00 宽容瑕疵', script) }}</span>
              <span>{{ uiText('2.00 重罰疵病', '2.00 重罚疵病', script) }}</span>
            </div>
          </div>
        </section>
      </aside>

      <!-- CENTER COLUMN: Streaming Couplet Feed -->
      <main
        class="col-feed"
        :class="{ 'mobile-hidden': mobilePane !== 'feed' }"
        :aria-label="uiText('集句候選結果流', '集句候选结果流', script)"
      >
        <!-- Stream Progress & Metrics Strip -->
        <div v-if="streamStage !== 'idle'" class="feed-toolbar" data-testid="feed-status-bar">
          <div class="stage-steps">
            <span v-if="profileData" class="stage-chip">
              {{ uiText('畫像', '画像', script) }} {{ profileData.latency_ms.toFixed(1) }}ms
            </span>
            <span v-if="recallData" class="stage-chip">
              {{ uiText('召回', '召回', script) }} {{ recallData.count }} ({{ recallData.latency_ms.toFixed(1) }}ms)
            </span>
            <span v-if="rerankLatencyMs !== null" class="stage-chip">
              {{ uiText('精排', '精排', script) }} {{ rerankLatencyMs.toFixed(0) }}ms
            </span>
            <span v-if="allRankedCandidates.length > 0" class="stage-chip" data-testid="local-rerank-ms">
              {{ uiText('重排', '重排', script) }} {{ localRerankMs }}ms
            </span>
            <span v-if="degradedMode" class="poetic-badge badge-suspect" data-testid="degraded-badge">
              {{ uiText('規則降級模式', '规则降级模式', script) }}
            </span>
          </div>

          <div style="font-size: 0.78rem; color: var(--text-secondary)">
            <template v-if="filteredPartition.main.length > 0">
              {{
                uiText(
                  `顯示 ${visibleCandidates.length} / ${filteredPartition.main.length} 條`,
                  `显示 ${visibleCandidates.length} / ${filteredPartition.main.length} 条`,
                  script
                )
              }}
              <span v-if="filteredPartition.hiddenSamePoemCount > 0" style="color: var(--text-muted)">
                （{{
                  uiText(
                    `已隱原配 ${filteredPartition.hiddenSamePoemCount}`,
                    `已隐原配 ${filteredPartition.hiddenSamePoemCount}`,
                    script
                  )
                }}）
              </span>
            </template>
          </div>
        </div>

        <!-- Error Banner -->
        <div
          v-if="searchError"
          class="validation-msg"
          role="alert"
          data-testid="search-error-banner"
        >
          {{ searchError }}
        </div>

        <!-- Idle Scholarly Welcome Guide -->
        <div
          v-if="streamStage === 'idle' && !searching"
          class="panel-box"
          style="padding: 22px 20px"
          data-testid="welcome-guide"
        >
          <h2 style="margin: 0 0 8px; font-family: var(--font-serif); font-size: 1.2rem">
            {{ uiText('集古人之成句，合今日之新聯', '集古人之成句，合今日之新联', script) }}
          </h2>
          <p style="margin: 0 0 14px; font-size: 0.88rem; color: var(--text-secondary); line-height: 1.65">
            {{
              uiText(
                '系統涵蓋全唐詩與全宋詩約二百七十萬五、七言單句，錨定傳承正體與平水韻一〇六部古音，以三通道對偶變換召回與緊湊交叉精排，按「體 · 病 · 檔」三維正交體系即時析字評聯。',
                '系统涵盖全唐诗与全宋诗约二百七十万五、七言单句，锚定传承正体与平水韵一〇六部古音，以三通道对偶变换召回与紧凑交叉精排，按“体 · 病 · 档”三维正交体系即时析字评联。',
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

        <!-- Zero-CLS Skeleton Placeholders during <30ms Recall / Rerank -->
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

        <!-- Candidate Cards Feed (Top-30 initial -> Expand All 100) -->
        <div v-else class="candidate-list" data-testid="candidate-list">
          <CandidateCard
            v-for="(cand, idx) in visibleCandidates"
            :key="cand.line_id"
            v-memo="[
              cand.line_id,
              cand.live_score,
              script,
              selectedLineId === cand.line_id,
              isCandidateInBasket(cand),
            ]"
            :candidate="cand"
            :rank="idx + 1"
            :script="script"
            :selected="selectedLineId === cand.line_id"
            :in-basket="isCandidateInBasket(cand)"
            @select="selectCandidateCard"
            @toggle-basket="(c) => toggleCandidateBasket(c, c.live_score, 'search')"
          />

          <div
            v-if="filteredPartition.main.length === 0 && !searching && !searchError"
            class="panel-box"
            style="text-align: center; color: var(--text-secondary)"
          >
            {{
              uiText(
                '當前篩選條件下無匹配候選句，可嘗試放寬朝代/檔位篩選或展開折疊項。',
                '当前筛选条件下无匹配候选句，可尝试放宽朝代/档位筛选或展开折叠项。',
                script
              )
            }}
          </div>

          <!-- Expand All Top-100 Button -->
          <button
            v-if="!showAll100 && filteredPartition.main.length > 30"
            type="button"
            class="secondary-btn"
            style="align-self: center; padding: 8px 20px; margin-top: 4px"
            data-testid="expand-all-btn"
            @click="showAll100 = true"
          >
            {{
              uiText(
                `展開全部 ${filteredPartition.main.length} 條`,
                `展开全部 ${filteredPartition.main.length} 条`,
                script
              )
            }}
          </button>

          <!-- Folded Full-Hezhang Notice -->
          <button
            v-if="foldFullHezhang && filteredPartition.foldedHezhang.length > 0"
            type="button"
            class="secondary-btn"
            style="align-self: stretch; color: var(--badge-defect-fg); border-style: dashed"
            data-testid="unfold-hezhang-banner"
            @click="foldFullHezhang = false"
          >
            {{
              uiText(
                `已折疊沉底 ${filteredPartition.foldedHezhang.length} 條「全句合掌」病聯 — 點擊展開檢視`,
                `已折叠沉底 ${filteredPartition.foldedHezhang.length} 条“全句合掌”病联 — 点击展开检视`,
                script
              )
            }}
          </button>
        </div>
      </main>

      <!-- RIGHT COLUMN: 3 Tabs (逐字詳解 | 自由評聯器 | 集句籃) -->
      <section
        class="col-workbench"
        :class="{ 'mobile-hidden': mobilePane !== 'workbench' }"
        :aria-label="uiText('評聯解析與集句籃工作台', '评联解析与集句篮工作台', script)"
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
            {{ uiText('自由評聯器', '自由评联器', script) }}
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
    <nav class="mobile-nav" :aria-label="uiText('行動端欄位切換', '移动端栏位切换', script)">
      <button
        type="button"
        class="mobile-nav-btn"
        :class="{ active: mobilePane === 'controls' }"
        @click="mobilePane = 'controls'"
      >
        {{ uiText('檢索調控', '检索调控', script) }}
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
        {{ uiText('詳解與評聯', '详解与评联', script) }}
      </button>
    </nav>
  </div>
</template>
