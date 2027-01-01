<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import type {
  CharGridCell,
  LineDetailResponse,
  ProfileEvent,
  RankedCandidate,
  ScriptMode,
} from '../types'
import { fetchLineDetail, getCachedLineDetail } from '../utils/api'
import {
  computeFormulaTerms,
  formatBorrowNoteEntry,
  formatCadenceBadge,
  formatDefectBadge,
  formatLvsuiCategory,
  formatPoeticTag,
  formatRelationBadge,
  formatScorePoints,
  formatSelfPairBadge,
  formatTierLabel,
  formatTierTitle,
  formatVariantSourceLabel,
  formatWordCapsule,
  isCleanClassicalVolume,
  isOriginCoupletParallel,
  isSuspectDefect,
  normalizeDynastyLabel,
  parseCadenceBreaks,
  relationBadgeKind,
  resolveTriLayerInfo,
  resolveUposMatchInfo,
  toneCharLabel,
  uiText,
} from '../utils/poetics'
import CharAlignmentGrid from './CharAlignmentGrid.vue'

const props = defineProps<{
  candidate: RankedCandidate | null
  queryProfile?: ProfileEvent | null
  script: ScriptMode
  alpha: number
  wt: number
  wd: number
  wb: number
  inBasket: boolean
}>()

const emit = defineEmits<{
  toggleBasket: [candidate: RankedCandidate]
  sendToExplain: [up: string, down: string]
}>()

const lineDetail = ref<LineDetailResponse | null>(null)
const loadingLine = ref(false)
const lineError = ref<string | null>(null)
let detailAbort: AbortController | null = null

async function loadPoemContext(lineId: number): Promise<void> {
  if (detailAbort) {
    detailAbort.abort()
    detailAbort = null
  }
  lineError.value = null
  const cached = getCachedLineDetail(lineId)
  if (cached) {
    lineDetail.value = cached
    loadingLine.value = false
    return
  }

  lineDetail.value = null
  if (lineId < 0) return

  loadingLine.value = true
  const controller = new AbortController()
  detailAbort = controller
  try {
    const detail = await fetchLineDetail(lineId, controller.signal)
    if (!controller.signal.aborted) {
      lineDetail.value = detail
    }
  } catch (err) {
    if (controller.signal.aborted) return
    lineError.value =
      err instanceof Error
        ? err.message
        : uiText('原詩載入失敗', '原诗载入失败', props.script)
  } finally {
    if (detailAbort === controller) {
      loadingLine.value = false
      detailAbort = null
    }
  }
}

watch(
  () => props.candidate?.line_id,
  (newId) => {
    if (typeof newId === 'number') {
      void loadPoemContext(newId)
    } else {
      lineDetail.value = null
      lineError.value = null
    }
  },
  { immediate: true }
)

const formula = computed(() => {
  if (!props.candidate) return null
  return computeFormulaTerms(props.candidate, props.alpha, props.wt, props.wd, props.wb)
})

const isNonParallelOrigin = computed(() =>
  Boolean(
    props.candidate?.is_origin_couplet && !isOriginCoupletParallel(props.candidate)
  )
)

const matchedQuerySide = computed<'up' | 'down' | null>(() => {
  const c = props.candidate
  const p = props.queryProfile
  if (!c || !p) return null
  if (c.up_text_trad === p.text_trad) return 'up'
  if (c.down_text_trad === p.text_trad) return 'down'
  return null
})

const queryCadenceBreaks = computed<number[]>(() => {
  if (!matchedQuerySide.value || !props.queryProfile) return []
  return parseCadenceBreaks(props.queryProfile.rhythm_str, props.queryProfile.segments)
})

const queryCadenceBadge = computed(() => {
  if (!matchedQuerySide.value || !props.queryProfile) return null
  return formatCadenceBadge(props.queryProfile, props.script)
})

const queryWordCapsules = computed(() => {
  if (!matchedQuerySide.value || !props.queryProfile?.words) return []
  return props.queryProfile.words.map((w) => formatWordCapsule(w, props.script))
})

const querySelfPairLabel = computed(() => {
  if (!matchedQuerySide.value || !props.queryProfile) return null
  return formatSelfPairBadge(props.queryProfile.self_pair, props.script)
})

const triLayer = computed(() => {
  if (!props.candidate) return null
  return resolveTriLayerInfo(props.candidate)
})

function cellUposInfo(cell: CharGridCell) {
  return resolveUposMatchInfo(cell, props.script)
}

function pct(val: number, max = 1.0): string {
  const ratio = Math.max(0, Math.min(1, val / max))
  return `${Math.round(ratio * 100)}%`
}

function relationBadgeClass(tag: string): string {
  const kind = relationBadgeKind(tag)
  if (kind === 'same-class' || kind === 'topo') return 'poetic-badge badge-style'
  if (kind === 'antonym') return 'poetic-badge badge-orig'
  if (kind === 'synonym') return 'poetic-badge badge-defect'
  return 'poetic-badge badge-tier'
}

function formatVariantSource(src: string): string {
  return formatVariantSourceLabel(src, props.script)
}
</script>

<template>
  <div class="tab-panel-body" data-testid="inspector-panel">
    <div v-if="!candidate" class="panel-box">
      <h3 class="section-heading">
        {{ uiText('逐字對仗詳解', '逐字对仗详解', script) }}
      </h3>
      <p style="margin: 0; font-size: 0.84rem; color: var(--text-secondary); line-height: 1.65">
        {{
          uiText(
            '請於左側輸入五言或七言詩句（或點選示例名句），點擊任一候選詩聯，即可查看逐字對仗析義、評聯細項與《瀛奎律髓》原詩評注。',
            '请于左侧输入五言或七言诗句（或点选示例名句），点击任一候选诗联，即可查看逐字对仗析义、评联细项与《瀛奎律髓》原诗评注。',
            script
          )
        }}
      </p>
    </div>

    <template v-else>
      <!-- Summary & Quick Actions -->
      <div class="panel-box">
        <div class="section-heading">
          <span style="font-family: var(--font-serif); font-size: 0.96rem">
            {{
              script === 'trad'
                ? `${candidate.up_text_trad} ／ ${candidate.down_text_trad}`
                : `${candidate.up_text_simp} ／ ${candidate.down_text_simp}`
            }}
          </span>
        </div>

        <div class="badges-wrap" style="margin-bottom: 10px">
          <span
            v-if="candidate.feedback_verdict === 'up'"
            class="poetic-badge badge-endorsed-seal"
          >
            ★ {{ uiText('已認佳對', '已认佳对', script) }}
          </span>
          <span v-if="isNonParallelOrigin" class="poetic-badge badge-prose-ref">
            {{ uiText('散行非對仗', '散行非对仗', script) }}
          </span>
          <span v-else-if="candidate.is_same_poem" class="poetic-badge badge-orig">
            {{ uiText('原配', '原配', script) }}
          </span>
          <span
            v-for="st in candidate.styles"
            :key="`ins-st-${st}`"
            class="poetic-badge badge-style"
          >
            {{ formatPoeticTag(st, script) }}
          </span>
          <span
            class="poetic-badge badge-tier"
            :title="formatTierTitle(candidate.tier, script)"
          >
            {{ formatTierLabel(candidate.tier, script) }}
          </span>
          <span
            v-for="df in candidate.defects"
            :key="`ins-df-${df}`"
            class="poetic-badge"
            :class="isSuspectDefect(df) ? 'badge-suspect' : 'badge-defect'"
            data-testid="inspector-badge-defect"
          >
            {{ formatDefectBadge(df, script, candidate) }}
          </span>
        </div>

        <CharAlignmentGrid
          :cells="candidate.char_grid"
          :script="script"
          :candidate-role="candidate.candidate_role"
          :defects="candidate.defects"
          :defect-details="candidate.defect_details"
          :cadence-breaks="queryCadenceBreaks"
        />

        <!-- Query Clause Cadence, Phrase Structure Capsules & Self-Pair Seal -->
        <div
          v-if="queryCadenceBadge || queryWordCapsules.length > 0 || querySelfPairLabel"
          class="couplet-cadence-box"
          data-testid="inspector-cadence-box"
        >
          <div class="couplet-cadence-line">
            <strong style="color: var(--text-secondary)">
              {{
                matchedQuerySide === 'up'
                  ? uiText('出句（上聯）', '出句（上联）', script)
                  : uiText('出句（下聯）', '出句（下联）', script)
              }}
            </strong>
            <span
              v-if="queryCadenceBadge"
              class="cadence-pill"
              :title="queryCadenceBadge.title"
            >
              {{ queryCadenceBadge.label }}
            </span>
            <span v-if="querySelfPairLabel" class="self-pair-badge">
              {{ querySelfPairLabel }}
            </span>
            <template v-for="(cap, cIdx) in queryWordCapsules" :key="`qcap-${cIdx}`">
              <span v-if="cIdx > 0" class="word-capsule-sep" aria-hidden="true">·</span>
              <span class="word-capsule">
                <span class="word-capsule-hanzi">{{ cap.text }}</span>
                <span class="word-capsule-tag">（{{ cap.tag }}）</span>
              </span>
            </template>
          </div>
        </div>

        <div style="margin-top: 10px; display: flex; gap: 6px; flex-wrap: wrap">
          <button
            type="button"
            class="secondary-btn"
            @click="emit('toggleBasket', candidate)"
          >
            {{
              inBasket
                ? uiText('✓ 已在集句籃', '✓ 已在集句篮', script)
                : uiText('+ 收入集句籃', '+ 收入集句篮', script)
            }}
          </button>
          <button
            type="button"
            class="secondary-btn"
            data-testid="send-to-explain-btn"
            @click="
              emit(
                'sendToExplain',
                script === 'trad' ? candidate.up_text_trad : candidate.up_text_simp,
                script === 'trad' ? candidate.down_text_trad : candidate.down_text_simp
              )
            "
          >
            {{ uiText('送入自由評聯推敲', '送入自由评联推敲', script) }}
          </button>
        </div>
      </div>

      <!-- F / S / ρ Three-Layer Poetics Card (對格三層品析) -->
      <div
        v-if="triLayer"
        class="panel-box"
        data-testid="tri-layer-card"
      >
        <h3 class="section-heading">
          <span>{{ uiText('對格三層品析', '对格三层品析', script) }}</span>
        </h3>
        <div class="tri-layer-list">
          <div class="tri-layer-row" data-testid="tri-layer-form">
            <span class="tri-layer-label">{{ uiText('形式對齊', '形式对齐', script) }}</span>
            <span>{{ script === 'trad' ? triLayer.form_trad : triLayer.form_simp }}</span>
          </div>
          <div class="tri-layer-row" data-testid="tri-layer-relation">
            <span class="tri-layer-label">{{ uiText('句間意脈', '句间意脉', script) }}</span>
            <span>{{ script === 'trad' ? triLayer.relation_trad : triLayer.relation_simp }}</span>
          </div>
          <div class="tri-layer-row" data-testid="tri-layer-reading">
            <span class="tri-layer-label">{{ uiText('字義取讀', '字义取读', script) }}</span>
            <span>{{ script === 'trad' ? triLayer.reading_trad : triLayer.reading_simp }}</span>
          </div>
        </div>

        <div
          v-if="triLayer.borrow_notes && triLayer.borrow_notes.length > 0"
          class="borrow-notes-box"
          data-testid="tri-layer-borrow-notes"
        >
          <div class="borrow-notes-heading">
            {{ uiText('借對雙讀析義（語境本義 ↔ 借音／借義支）', '借对双读析义（语境本义 ↔ 借音／借义支）', script) }}
          </div>
          <div
            v-for="(bn, bIdx) in triLayer.borrow_notes"
            :key="`bn-${bIdx}`"
          >
            <strong>{{ formatBorrowNoteEntry(bn, candidate, script).prefix }}</strong>
            <span>{{ formatBorrowNoteEntry(bn, candidate, script).body }}</span>
          </div>
        </div>
      </div>

      <!-- Per-Character Alignment Relation Breakdown -->
      <div class="panel-box" data-testid="alignment-breakdown">
        <h3 class="section-heading">
          <span>{{ uiText('逐字對仗析義', '逐字对仗析义', script) }}</span>
        </h3>
        <div class="rel-detail-list">
          <div
            v-for="cell in candidate.char_grid"
            :key="`rel-${cell.pos}`"
            class="rel-detail-row"
          >
            <span style="font-size: 0.74rem; color: var(--text-muted); white-space: nowrap">
              {{ uiText(`第${cell.pos + 1}字`, `第${cell.pos + 1}字`, script) }}
            </span>
            <strong style="font-family: var(--font-serif); font-size: 0.94rem; white-space: nowrap">
              {{
                script === 'trad'
                  ? `${cell.up_char_trad}／${cell.down_char_trad}`
                  : `${cell.up_char_simp}／${cell.down_char_simp}`
              }}
            </strong>
            <span
              style="
                color: var(--text-secondary);
                font-size: 0.74rem;
                min-width: 0;
                overflow: hidden;
                text-overflow: ellipsis;
                white-space: nowrap;
              "
              :title="`${script === 'trad' ? cell.up_label_trad : cell.up_label_simp} 對 ${script === 'trad' ? cell.down_label_trad : cell.down_label_simp}（${toneCharLabel(cell.up_tone, cell.up_tone_symbol)}對${toneCharLabel(cell.down_tone, cell.down_tone_symbol)}）`"
            >
              {{
                script === 'trad'
                  ? `${cell.up_label_trad} · ${cell.down_label_trad}`
                  : `${cell.up_label_simp} · ${cell.down_label_simp}`
              }}
            </span>
            <div style="display: inline-flex; align-items: center; gap: 4px; flex-wrap: wrap; justify-content: flex-end">
              <template v-if="cell.relation_tag">
                <span
                  v-if="cellUposInfo(cell).level === 'broad'"
                  class="poetic-badge badge-broad-upos"
                  data-testid="upos-match-badge"
                >
                  {{ cellUposInfo(cell).label }}
                </span>
                <span
                  :class="relationBadgeClass(cell.relation_tag)"
                  data-testid="relation-tag-badge"
                >
                  {{ formatRelationBadge(cell, script) }}
                </span>
              </template>
              <span
                v-else-if="cellUposInfo(cell).level === 'broad'"
                class="poetic-badge badge-broad-upos"
                data-testid="upos-match-badge"
              >
                {{ cellUposInfo(cell).label }}
              </span>
              <span
                v-else-if="cellUposInfo(cell).level === 'exact'"
                class="poetic-badge badge-exact-upos"
                data-testid="upos-match-badge"
              >
                {{ cellUposInfo(cell).label }}
              </span>
              <span
                v-else
                style="font-size: 0.73rem; color: var(--text-muted); white-space: nowrap"
                data-testid="upos-match-badge"
              >
                {{ cellUposInfo(cell).label }}
              </span>
            </div>
          </div>
        </div>
        <div class="poetic-caliber-note" data-testid="gongdui-caliber-note">
          {{
            uiText(
              '註：嚴整「工對」須字位詞品與短語意節兩相勻稱；動、形謂詞或通名、專名跨品相偶者（標淡琥珀色「通對」），悉歸「寬對」通融之格。',
              '注：严整“工对”须字位词品与短语意节两相匀称；动、形谓词或通名、专名跨品相偶者（标淡琥珀色“通对”），悉归“宽对”通融之格。',
              script
            )
          }}
        </div>
      </div>

      <!-- Literary Evaluation Breakdown (No Math Formulas) -->
      <div v-if="formula" class="panel-box" data-testid="formula-breakdown">
        <h3 class="section-heading">
          <span>{{ uiText('評聯細項解析', '评联细项解析', script) }}</span>
          <span class="slider-value">
            {{ uiText('契合度', '契合度', script) }} {{ formatScorePoints(formula.score) }} {{ uiText('分', '分', script) }}
          </span>
        </h3>

        <div class="formula-row">
          <span>{{ uiText('句式結構對稱', '句式结构对称', script) }}</span>
          <div class="formula-track">
            <div class="formula-fill" :style="{ width: pct(candidate.s_syn) }"></div>
          </div>
          <span class="formula-val">{{ Math.round(candidate.s_syn * 100) }}%</span>
        </div>

        <div class="formula-row">
          <span>{{ uiText('名物義類相稱', '名物义类相称', script) }}</span>
          <div class="formula-track">
            <div class="formula-fill" :style="{ width: pct(candidate.s_sem) }"></div>
          </div>
          <span class="formula-val">{{ Math.round(candidate.s_sem * 100) }}%</span>
        </div>

        <div class="formula-row">
          <span>{{ uiText('平仄聲律諧和', '平仄声律谐和', script) }}</span>
          <div class="formula-track">
            <div class="formula-fill" :style="{ width: pct(formula.toneFactor) }"></div>
          </div>
          <span class="formula-val">{{ Math.round(formula.toneFactor * 100) }}%</span>
        </div>

        <div class="formula-row">
          <span>{{ uiText('用字避忌無瑕', '用字避忌无瑕', script) }}</span>
          <div class="formula-track">
            <div
              class="formula-fill"
              :class="{ warn: formula.defectFactor < 0.75 }"
              :style="{ width: pct(formula.defectFactor) }"
            ></div>
          </div>
          <span class="formula-val">{{ Math.round(formula.defectFactor * 100) }}%</span>
        </div>

        <div v-if="candidate.topo_bonus > 0" class="formula-row">
          <span>{{ uiText('疊字回環巧對', '叠字回环巧对', script) }}</span>
          <div class="formula-track">
            <div class="formula-fill good" :style="{ width: pct(candidate.topo_bonus, 0.12) }"></div>
          </div>
          <span class="formula-val">{{ uiText('佳妙加成', '佳妙加成', script) }}</span>
        </div>

        <div v-if="formula.antiTerm > 0.005" class="formula-row">
          <span>{{ uiText('反意相成妙對', '反意相成妙对', script) }}</span>
          <div class="formula-track">
            <div class="formula-fill good" :style="{ width: pct(formula.antiTerm, 0.08) }"></div>
          </div>
          <span class="formula-val">{{ uiText('佳妙加成', '佳妙加成', script) }}</span>
        </div>
      </div>

      <!-- Source Poem Full Context + Fang Hui Yingkui Lvsui + Siku Variants -->
      <div class="panel-box" data-testid="poem-context-box">
        <h3 class="section-heading">
          <span>{{ uiText('原詩全文與《瀛奎律髓》評注', '原诗全文与《瀛奎律髓》评注', script) }}</span>
        </h3>

        <div v-if="loadingLine" style="font-size: 0.82rem; color: var(--text-muted)">
          {{ uiText('正在調閱原詩全文與版本異文…', '正在调阅原诗全文与版本异文…', script) }}
        </div>

        <div v-else-if="lineError" class="validation-msg">
          <span>{{ lineError }}</span>
          <button
            type="button"
            class="secondary-btn"
            style="margin-left: 8px; padding: 2px 7px"
            @click="loadPoemContext(candidate.line_id)"
          >
            {{ uiText('重試', '重试', script) }}
          </button>
        </div>

        <template v-else-if="lineDetail">
          <div style="font-size: 0.84rem; color: var(--text-secondary); margin-bottom: 8px">
            <strong>
              [{{ normalizeDynastyLabel(lineDetail.dynasty, script) }}]
              {{ script === 'trad' ? lineDetail.author : lineDetail.author_simp || lineDetail.author }}
              《{{ script === 'trad' ? lineDetail.title : lineDetail.title_simp || lineDetail.title }}》
            </strong>
            <span
              v-if="isCleanClassicalVolume(lineDetail.volume)"
              style="margin-left: 6px; color: var(--text-muted)"
            >
              （{{ lineDetail.volume }}）
            </span>
          </div>

          <div class="poem-lines-box">
            <div
              v-for="ln in lineDetail.lines"
              :key="`pln-${ln.index}`"
              class="poem-line-item"
              :class="{ highlighted: ln.is_highlighted || ln.index === lineDetail.highlight_index }"
            >
              {{ script === 'trad' ? ln.text_trad : ln.text_simp || ln.text_trad }}
            </div>
          </div>

          <!-- Siku Textual Variants -->
          <div
            v-if="lineDetail.variants && lineDetail.variants.length > 0"
            style="margin-top: 10px"
            data-testid="line-variants-box"
          >
            <div style="font-size: 0.78rem; font-weight: 700; margin-bottom: 4px">
              {{ uiText('版本異文對照', '版本异文对照', script) }}
            </div>
            <div
              v-for="(v, vIdx) in lineDetail.variants"
              :key="`var-${vIdx}`"
              class="ambig-note"
            >
              <strong>{{ formatVariantSource(v.source) }}：</strong>
              <span style="font-family: var(--font-serif)">
                {{ script === 'trad' ? v.variant_text_trad : v.variant_text_simp || v.variant_text_trad }}
              </span>
            </div>
          </div>

          <!-- Fang Hui Yingkui Lvsui Commentary -->
          <div
            v-if="lineDetail.lvsui_info"
            class="fanghui-quote"
            data-testid="lvsui-comment-box"
          >
            <div style="font-weight: 700; color: var(--text-primary); margin-bottom: 3px">
              {{
                uiText(
                  `元·方回《瀛奎律髓》卷 ${lineDetail.lvsui_info.volume} · ${formatLvsuiCategory(lineDetail.lvsui_info.category, script)}`,
                  `元·方回《瀛奎律髓》卷 ${lineDetail.lvsui_info.volume} · ${formatLvsuiCategory(lineDetail.lvsui_info.category, script)}`,
                  script
                )
              }}
            </div>
            <div v-if="lineDetail.lvsui_info.fanghui_comment">
              {{
                script === 'trad'
                  ? lineDetail.lvsui_info.fanghui_comment
                  : lineDetail.lvsui_info.fanghui_comment_simp ||
                    lineDetail.lvsui_info.fanghui_comment
              }}
            </div>
          </div>
        </template>
      </div>
    </template>
  </div>
</template>
