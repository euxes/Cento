<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import type { ExplainResponse, ScoredCandidate, ScriptMode } from '../types'
import { fetchExplain } from '../utils/api'
import {
  computeFormulaTerms,
  EXPLAIN_PRESETS,
  formatPoeticTag,
  formatRelationBadge,
  formatScorePoints,
  formatTierLabel,
  formatTierTitle,
  humanizeDiagnostic,
  isSuspectDefect,
  relationBadgeKind,
  uiText,
  validateCoupletPairInput,
} from '../utils/poetics'
import CharAlignmentGrid from './CharAlignmentGrid.vue'

const props = defineProps<{
  script: ScriptMode
  alpha: number
  wt: number
  wd: number
  wb: number
  seedPair?: { up: string; down: string; nonce: number } | null
  isSavedFn: (upTrad: string, downTrad: string) => boolean
}>()

const emit = defineEmits<{
  saveToBasket: [candidate: ScoredCandidate, score: number]
}>()

const upInput = ref('')
const downInput = ref('')
const loading = ref(false)
const clientError = ref<string | null>(null)
const serverError = ref<string | null>(null)
const result = ref<ExplainResponse | null>(null)
let explainAbort: AbortController | null = null

const liveValidation = computed(() => {
  if (!upInput.value.trim() && !downInput.value.trim()) return null
  if (!upInput.value.trim() || !downInput.value.trim()) return null
  const check = validateCoupletPairInput(upInput.value, downInput.value, props.script)
  return check.error
})

async function runEvaluation(): Promise<void> {
  clientError.value = null
  serverError.value = null
  const check = validateCoupletPairInput(upInput.value, downInput.value, props.script)
  if (!check.valid) {
    clientError.value = check.error
    return
  }

  if (explainAbort) {
    explainAbort.abort()
  }
  const controller = new AbortController()
  explainAbort = controller
  loading.value = true

  try {
    const res = await fetchExplain(check.up, check.down, controller.signal)
    if (!controller.signal.aborted) {
      result.value = res
    }
  } catch (err) {
    if (controller.signal.aborted) return
    serverError.value =
      err instanceof Error ? err.message : uiText('評聯請求失敗', '评联请求失败', props.script)
  } finally {
    if (explainAbort === controller) {
      loading.value = false
      explainAbort = null
    }
  }
}

function applyPreset(up: string, down: string): void {
  upInput.value = up
  downInput.value = down
  void runEvaluation()
}

function swapLines(): void {
  const tmp = upInput.value
  upInput.value = downInput.value
  downInput.value = tmp
  if (upInput.value.trim() && downInput.value.trim()) {
    void runEvaluation()
  }
}

watch(
  () => props.seedPair?.nonce,
  () => {
    if (props.seedPair && props.seedPair.up && props.seedPair.down) {
      upInput.value = props.seedPair.up
      downInput.value = props.seedPair.down
      void runEvaluation()
    }
  }
)

const formula = computed(() => {
  if (!result.value) return null
  return computeFormulaTerms(result.value, props.alpha, props.wt, props.wd, props.wb)
})

const tailBannerText = computed(() => {
  const r = result.value
  if (!r) return ''
  if (r.tail_diagnostic) {
    return humanizeDiagnostic(r.tail_diagnostic, props.script)
  }
  if (!r.tail_tone_valid) {
    return uiText(
      '尾字失對：上下聯末字平仄未合「上仄下平」古音定格。',
      '尾字失对：上下联末字平仄未合“上仄下平”古音定格。',
      props.script
    )
  }
  return ''
})

const deduplicatedDiagnostics = computed<string[]>(() => {
  const r = result.value
  if (!r || !r.diagnostics || r.diagnostics.length === 0) return []
  const tailRaw = (r.tail_diagnostic || '').trim()
  const banner = tailBannerText.value
  const seen = new Set<string>()
  if (banner) seen.add(banner)
  const out: string[] = []
  for (const raw of r.diagnostics) {
    if (tailRaw && raw.trim() === tailRaw) continue
    const humanized = humanizeDiagnostic(raw, props.script)
    if (humanized && !seen.has(humanized)) {
      seen.add(humanized)
      out.push(humanized)
    }
  }
  return out
})

const alreadyInBasket = computed(() => {
  if (!result.value) return false
  return props.isSavedFn(result.value.up_text_trad, result.value.down_text_trad)
})

function relationBadgeClass(tag: string): string {
  const kind = relationBadgeKind(tag)
  if (kind === 'same-class' || kind === 'topo') return 'poetic-badge badge-style'
  if (kind === 'antonym') return 'poetic-badge badge-orig'
  if (kind === 'synonym') return 'poetic-badge badge-defect'
  return 'poetic-badge badge-tier'
}
</script>

<template>
  <div class="tab-panel-body" data-testid="free-evaluator-panel">
    <div class="panel-box">
      <h3 class="section-heading">
        <span>{{ uiText('雙句自由評聯', '双句自由评联', script) }}</span>
        <button type="button" class="secondary-btn" @click="swapLines">
          {{ uiText('⇅ 交換上下聯', '⇅ 交换上下联', script) }}
        </button>
      </h3>

      <form @submit.prevent="runEvaluation">
        <div style="display: flex; flex-direction: column; gap: 8px">
          <div>
            <label
              for="explain-up-input"
              style="display: block; font-size: 0.78rem; font-weight: 600; margin-bottom: 3px"
            >
              {{ uiText('上聯（出句）', '上联（出句）', script) }}
            </label>
            <input
              id="explain-up-input"
              v-model="upInput"
              type="text"
              class="verse-input"
              :placeholder="uiText('如：身無彩鳳雙飛翼', '如：身无彩凤双飞翼', script)"
              data-testid="explain-up-input"
            />
          </div>

          <div>
            <label
              for="explain-down-input"
              style="display: block; font-size: 0.78rem; font-weight: 600; margin-bottom: 3px"
            >
              {{ uiText('下聯（對句）', '下联（对句）', script) }}
            </label>
            <input
              id="explain-down-input"
              v-model="downInput"
              type="text"
              class="verse-input"
              :placeholder="uiText('如：心有靈犀一點通', '如：心有灵犀一点通', script)"
              data-testid="explain-down-input"
            />
          </div>

          <button
            type="submit"
            class="primary-btn"
            :disabled="loading"
            data-testid="explain-submit-btn"
          >
            {{
              loading
                ? uiText('正在推敲平仄與對仗…', '正在推敲平仄与对仗…', script)
                : uiText('品評此聯', '品评此联', script)
            }}
          </button>
        </div>
      </form>

      <div
        v-if="clientError || liveValidation || serverError"
        class="validation-msg"
        role="alert"
        data-testid="explain-error"
      >
        {{ serverError || clientError || liveValidation }}
      </div>

      <div style="margin-top: 10px">
        <div style="font-size: 0.75rem; color: var(--text-muted); margin-bottom: 5px">
          {{ uiText('名聯示例（點擊即評）：', '名联示例（点击即评）：', script) }}
        </div>
        <div class="preset-group">
          <button
            v-for="p in EXPLAIN_PRESETS"
            :key="p.upTrad"
            type="button"
            class="preset-pill"
            :title="script === 'trad' ? p.tagTrad : p.tagSimp"
            data-testid="explain-preset-pill"
            @click="
              applyPreset(
                script === 'trad' ? p.upTrad : p.upSimp,
                script === 'trad' ? p.downTrad : p.downSimp
              )
            "
          >
            {{
              script === 'trad'
                ? `${p.upTrad} ／ ${p.downTrad}`
                : `${p.upSimp} ／ ${p.downSimp}`
            }}
          </button>
        </div>
      </div>
    </div>

    <!-- Evaluation Result -->
    <template v-if="result && formula">
      <div class="panel-box" data-testid="explain-result-box">
        <div class="card-top-row">
          <div class="rank-score-group">
            <span style="font-size: 0.8rem; font-weight: 700">
              {{ uiText('契合評分', '契合评分', script) }}
            </span>
            <span class="total-score-pill" data-testid="explain-total-score">
              {{ formatScorePoints(formula.score) }} {{ uiText('分', '分', script) }}
            </span>
          </div>

          <div class="badges-wrap">
            <span
              v-for="st in result.styles"
              :key="`ex-st-${st}`"
              class="poetic-badge badge-style"
              data-testid="explain-badge-style"
            >
              {{ formatPoeticTag(st, script) }}
            </span>
            <span
              class="poetic-badge badge-tier"
              :title="formatTierTitle(result.tier, script)"
              data-testid="explain-badge-tier"
            >
              {{ formatTierLabel(result.tier, script) }}
            </span>
            <span
              v-for="df in result.defects"
              :key="`ex-df-${df}`"
              class="poetic-badge"
              :class="isSuspectDefect(df) ? 'badge-suspect' : 'badge-defect'"
              data-testid="explain-badge-defect"
            >
              {{ formatPoeticTag(df, script) }}
            </span>
          </div>
        </div>

        <!-- Single Deduplicated Tail Tone Alert -->
        <div
          v-if="tailBannerText"
          class="validation-msg"
          style="margin-bottom: 9px"
          data-testid="explain-tail-diagnostic"
        >
          {{ tailBannerText }}
        </div>

        <CharAlignmentGrid
          :cells="result.char_grid"
          :script="script"
          candidate-role="pair"
        />

        <!-- Humanized Bilingual Poetic Commentary -->
        <div
          v-if="deduplicatedDiagnostics.length > 0"
          style="margin-top: 9px; display: flex; flex-direction: column; gap: 5px"
        >
          <div
            v-for="(diag, dIdx) in deduplicatedDiagnostics"
            :key="`diag-${dIdx}`"
            style="font-size: 0.8rem; color: var(--text-secondary); line-height: 1.55"
          >
            • {{ diag }}
          </div>
        </div>

        <div class="rel-detail-list" style="margin-top: 10px">
          <div
            v-for="cell in result.char_grid"
            :key="`ex-rel-${cell.pos}`"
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
                font-size: 0.74rem;
                color: var(--text-secondary);
                min-width: 0;
                overflow: hidden;
                text-overflow: ellipsis;
                white-space: nowrap;
              "
            >
              {{
                script === 'trad'
                  ? `${cell.up_label_trad} · ${cell.down_label_trad}`
                  : `${cell.up_label_simp} · ${cell.down_label_simp}`
              }}
            </span>
            <span
              v-if="cell.relation_tag"
              :class="relationBadgeClass(cell.relation_tag)"
            >
              {{ formatRelationBadge(cell, script) }}
            </span>
            <span v-else style="font-size: 0.73rem; color: var(--text-muted); white-space: nowrap">
              {{ cell.upos_match ? uiText('詞性相稱', '词性相称', script) : '—' }}
            </span>
          </div>
        </div>

        <div style="margin-top: 10px; display: flex; justify-content: flex-end">
          <button
            type="button"
            class="basket-add-btn"
            :class="{ saved: alreadyInBasket }"
            @click="emit('saveToBasket', result, formula.score)"
          >
            {{
              alreadyInBasket
                ? uiText('✓ 已在集句籃', '✓ 已在集句篮', script)
                : uiText('+ 收入集句籃', '+ 收入集句篮', script)
            }}
          </button>
        </div>
      </div>
    </template>
  </div>
</template>
