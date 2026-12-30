<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import type { LineDetailResponse, RankedCandidate, ScriptMode } from '../types'
import { fetchLineDetail, getCachedLineDetail } from '../utils/api'
import {
  computeFormulaTerms,
  formatPoeticTag,
  formatRelationBadge,
  formatTierTitle,
  isSuspectDefect,
  normalizeDynastyLabel,
  relationBadgeKind,
  uiText,
} from '../utils/poetics'
import CharAlignmentGrid from './CharAlignmentGrid.vue'

const props = defineProps<{
  candidate: RankedCandidate | null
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
        : uiText('原詩上下文載入失敗', '原诗上下文载入失败', props.script)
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
</script>

<template>
  <div class="tab-panel-body" data-testid="inspector-panel">
    <div v-if="!candidate" class="panel-box">
      <h3 class="section-heading">
        {{ uiText('逐字對仗詳解', '逐字对仗详解', script) }}
      </h3>
      <p style="margin: 0; font-size: 0.84rem; color: var(--text-secondary)">
        {{
          uiText(
            '請於左側輸入五/七言詩句或點選典範錨點，點擊任意候選卡片即可零延遲檢視逐字對位關係、有界正定評分拆解與《瀛奎律髓》原詩校注。',
            '请于左侧输入五/七言诗句或点选典范锚点，点击任意候选卡片即可零延迟检视逐字对位关系、有界正定评分拆解与《瀛奎律髓》原诗校注。',
            script
          )
        }}
      </p>
    </div>

    <template v-else>
      <!-- Summary & Quick Actions -->
      <div class="panel-box">
        <div class="section-heading">
          <span>
            {{
              script === 'trad'
                ? `${candidate.up_text_trad} ／ ${candidate.down_text_trad}`
                : `${candidate.up_text_simp} ／ ${candidate.down_text_simp}`
            }}
          </span>
        </div>

        <div class="badges-wrap" style="margin-bottom: 10px">
          <span v-if="candidate.is_same_poem" class="poetic-badge badge-orig">
            {{ uiText('原配', '原配', script) }}
          </span>
          <span
            v-for="st in candidate.styles"
            :key="`ins-st-${st}`"
            class="poetic-badge badge-style"
          >
            {{ formatPoeticTag(st, script) }}
          </span>
          <span class="poetic-badge badge-tier">
            {{ formatTierTitle(candidate.tier, script) }}
          </span>
          <span
            v-for="df in candidate.defects"
            :key="`ins-df-${df}`"
            class="poetic-badge"
            :class="isSuspectDefect(df) ? 'badge-suspect' : 'badge-defect'"
          >
            {{ formatPoeticTag(df, script) }}
          </span>
        </div>

        <CharAlignmentGrid
          :cells="candidate.char_grid"
          :script="script"
          :candidate-role="candidate.candidate_role"
        />

        <div style="margin-top: 10px; display: flex; gap: 6px; flex-wrap: wrap">
          <button
            type="button"
            class="secondary-btn"
            @click="emit('toggleBasket', candidate)"
          >
            {{
              inBasket
                ? uiText('✓ 已收錄集句籃', '✓ 已收录集句篮', script)
                : uiText('+ 加入集句籃', '+ 加入集句篮', script)
            }}
          </button>
          <button
            type="button"
            class="secondary-btn"
            @click="
              emit(
                'sendToExplain',
                script === 'trad' ? candidate.up_text_trad : candidate.up_text_simp,
                script === 'trad' ? candidate.down_text_trad : candidate.down_text_simp
              )
            "
          >
            {{ uiText('送入自由評聯器推敲', '送入自由评联器推敲', script) }}
          </button>
        </div>
      </div>

      <!-- Per-Character Alignment Relation Breakdown (0ms Zero-Network) -->
      <div class="panel-box" data-testid="alignment-breakdown">
        <h3 class="section-heading">
          <span>{{ uiText('逐位詞性·義類與關係裁決', '逐位词性·义类与关系裁决', script) }}</span>
        </h3>
        <div class="rel-detail-list">
          <div
            v-for="cell in candidate.char_grid"
            :key="`rel-${cell.pos}`"
            class="rel-detail-row"
          >
            <span style="font-family: var(--font-mono); color: var(--text-muted)">
              #{{ cell.pos + 1 }}
            </span>
            <strong style="font-family: var(--font-serif); font-size: 0.96rem">
              {{
                script === 'trad'
                  ? `${cell.up_char_trad} / ${cell.down_char_trad}`
                  : `${cell.up_char_simp} / ${cell.down_char_simp}`
              }}
            </strong>
            <span style="color: var(--text-secondary); font-size: 0.75rem">
              {{
                script === 'trad'
                  ? `${cell.up_label_trad} ↔ ${cell.down_label_trad}`
                  : `${cell.up_label_simp} ↔ ${cell.down_label_simp}`
              }}
              ({{ cell.up_tone_symbol }}/{{ cell.down_tone_symbol }})
            </span>
            <span
              v-if="cell.relation_tag"
              :class="relationBadgeClass(cell.relation_tag)"
              data-testid="relation-tag-badge"
            >
              {{ formatRelationBadge(cell, script) }}
            </span>
            <span v-else style="font-size: 0.73rem; color: var(--text-muted)">
              {{ cell.upos_match ? uiText('詞性相稱', '词性相称', script) : '—' }}
            </span>
          </div>
        </div>
      </div>

      <!-- Bounded Positive Composite Formula Term Bars -->
      <div v-if="formula" class="panel-box" data-testid="formula-breakdown">
        <h3 class="section-heading">
          <span>{{ uiText('有界正定評分拆解', '有界正定评分拆解', script) }}</span>
          <span class="slider-value">{{ formula.score.toFixed(4) }}</span>
        </h3>

        <div class="formula-row">
          <span>{{ uiText('句法對齊 S_syn', '句法对齐 S_syn', script) }}</span>
          <div class="formula-track">
            <div class="formula-fill" :style="{ width: pct(candidate.s_syn) }"></div>
          </div>
          <span class="formula-val">{{ candidate.s_syn.toFixed(3) }}</span>
        </div>

        <div class="formula-row">
          <span>{{ uiText('義類相稱 S_sem', '义类相称 S_sem', script) }}</span>
          <div class="formula-track">
            <div class="formula-fill" :style="{ width: pct(candidate.s_sem) }"></div>
          </div>
          <span class="formula-val">{{ candidate.s_sem.toFixed(3) }}</span>
        </div>

        <div class="formula-row">
          <span>{{ uiText('複字回環加成', '复字回环加成', script) }}</span>
          <div class="formula-track">
            <div class="formula-fill good" :style="{ width: pct(candidate.topo_bonus, 0.16) }"></div>
          </div>
          <span class="formula-val">+{{ candidate.topo_bonus.toFixed(3) }}</span>
        </div>

        <div class="formula-row">
          <span>{{ uiText('聲律係數 γ^w_t', '声律系数 γ^w_t', script) }}</span>
          <div class="formula-track">
            <div class="formula-fill" :style="{ width: pct(formula.toneFactor) }"></div>
          </div>
          <span class="formula-val">×{{ formula.toneFactor.toFixed(3) }}</span>
        </div>

        <div class="formula-row">
          <span>{{ uiText('無瑕係數 1-w_d·Σδ', '无瑕系数 1-w_d·Σδ', script) }}</span>
          <div class="formula-track">
            <div
              class="formula-fill"
              :class="{ warn: formula.defectFactor < 0.7 }"
              :style="{ width: pct(formula.defectFactor) }"
            ></div>
          </div>
          <span class="formula-val">×{{ formula.defectFactor.toFixed(3) }}</span>
        </div>

        <div class="formula-row">
          <span>{{ uiText('反對正向激勵', '反对正向激励', script) }}</span>
          <div class="formula-track">
            <div class="formula-fill good" :style="{ width: pct(formula.antiTerm, 0.08) }"></div>
          </div>
          <span class="formula-val">+{{ formula.antiTerm.toFixed(3) }}</span>
        </div>
      </div>

      <!-- Source Poem Full Context + Fang Hui Yingkui Lvsui + Siku Variants -->
      <div class="panel-box" data-testid="poem-context-box">
        <h3 class="section-heading">
          <span>{{ uiText('原詩全文與《瀛奎律髓》校注', '原诗全文与《瀛奎律髓》校注', script) }}</span>
        </h3>

        <div v-if="loadingLine" style="font-size: 0.82rem; color: var(--text-muted)">
          {{ uiText('正在調閱原詩卷次與四庫異文…', '正在调阅原诗卷次与四库异文…', script) }}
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
          <div style="font-size: 0.82rem; color: var(--text-secondary); margin-bottom: 8px">
            <strong>
              [{{ normalizeDynastyLabel(lineDetail.dynasty, script) }}]
              {{ script === 'trad' ? lineDetail.author : lineDetail.author_simp || lineDetail.author }}
              《{{ script === 'trad' ? lineDetail.title : lineDetail.title_simp || lineDetail.title }}》
            </strong>
            <span v-if="lineDetail.volume" style="margin-left: 6px; color: var(--text-muted)">
              ({{ lineDetail.volume }})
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
              {{ uiText('四庫本異文對照', '四库本异文对照', script) }}
            </div>
            <div
              v-for="(v, vIdx) in lineDetail.variants"
              :key="`var-${vIdx}`"
              class="ambig-note"
            >
              <strong>{{ v.source }}：</strong>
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
                  `元·方回《瀛奎律髓》卷 ${lineDetail.lvsui_info.volume} · ${lineDetail.lvsui_info.category}`,
                  `元·方回《瀛奎律髓》卷 ${lineDetail.lvsui_info.volume} · ${lineDetail.lvsui_info.category}`,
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
