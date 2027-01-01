<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import type {
  CharGridCell,
  ExplainResponse,
  ProfileEvent,
  ScoredCandidate,
  ScriptMode,
} from '../types'
import { fetchExplain } from '../utils/api'
import {
  computeFormulaTerms,
  EXPLAIN_PRESETS,
  formatBorrowNoteEntry,
  formatCadenceBadge,
  formatDefectBadge,
  formatPoeticTag,
  formatRelationBadge,
  formatScorePoints,
  formatSelfPairBadge,
  formatTierLabel,
  formatTierTitle,
  formatWordCapsule,
  humanizeDiagnostic,
  isSuspectDefect,
  parseCadenceBreaks,
  relationBadgeKind,
  resolveTriLayerInfo,
  resolveUposMatchInfo,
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

type EvalTrigger = 'submit' | 'swap' | 'preset' | 'seed'

const upInput = ref('')
const downInput = ref('')
const loading = ref(false)
const clientError = ref<string | null>(null)
const serverError = ref<string | null>(null)
const result = ref<ExplainResponse | null>(null)
const refreshedHintKind = ref<'none' | 'initial' | 'refreshed'>('none')
const pulsePhase = ref<0 | 1 | 2>(0)
let suppressInputWatch = false
let explainAbort: AbortController | null = null

const MIN_EVAL_TRANSITION_MS = 170

watch([upInput, downInput], () => {
  if (!suppressInputWatch) {
    refreshedHintKind.value = 'none'
  }
})

const liveValidation = computed(() => {
  if (!upInput.value.trim() && !downInput.value.trim()) return null
  if (!upInput.value.trim() || !downInput.value.trim()) return null
  const check = validateCoupletPairInput(upInput.value, downInput.value, props.script)
  return check.error
})

async function runEvaluation(trigger: EvalTrigger = 'submit'): Promise<void> {
  clientError.value = null
  serverError.value = null
  const check = validateCoupletPairInput(upInput.value, downInput.value, props.script)
  if (!check.valid) {
    refreshedHintKind.value = 'none'
    clientError.value = check.error
    return
  }

  if (explainAbort) {
    explainAbort.abort()
  }
  const controller = new AbortController()
  explainAbort = controller
  const hadPreviousResult = result.value !== null
  const startedAt = performance.now()
  refreshedHintKind.value = 'none'
  loading.value = true

  try {
    const res = await fetchExplain(check.up, check.down, controller.signal)
    const elapsed = performance.now() - startedAt
    if (elapsed < MIN_EVAL_TRANSITION_MS && !controller.signal.aborted) {
      await new Promise<void>((resolve) =>
        setTimeout(resolve, MIN_EVAL_TRANSITION_MS - elapsed)
      )
    }
    if (!controller.signal.aborted) {
      result.value = res
      pulsePhase.value = pulsePhase.value === 1 ? 2 : 1
      if (trigger === 'submit' || trigger === 'swap') {
        refreshedHintKind.value =
          hadPreviousResult || trigger === 'swap' ? 'refreshed' : 'initial'
      } else {
        refreshedHintKind.value = 'none'
      }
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
  suppressInputWatch = true
  upInput.value = up
  downInput.value = down
  suppressInputWatch = false
  void runEvaluation('preset')
}

function swapLines(): void {
  suppressInputWatch = true
  const tmp = upInput.value
  upInput.value = downInput.value
  downInput.value = tmp
  suppressInputWatch = false
  if (upInput.value.trim() && downInput.value.trim()) {
    void runEvaluation('swap')
  }
}

watch(
  () => props.seedPair?.nonce,
  () => {
    if (props.seedPair && props.seedPair.up && props.seedPair.down) {
      suppressInputWatch = true
      upInput.value = props.seedPair.up
      downInput.value = props.seedPair.down
      suppressInputWatch = false
      void runEvaluation('seed')
    }
  }
)

const formula = computed(() => {
  if (!result.value) return null
  return computeFormulaTerms(result.value, props.alpha, props.wt, props.wd, props.wb)
})

const isRolesReversed = computed<boolean>(() => {
  const r = result.value
  if (!r || r.tail_tone_valid) return false
  if (r.roles_reversed) return true
  if (r.tail_diagnostic && /反置|互換|互换|颠倒|顛倒/.test(r.tail_diagnostic)) {
    return true
  }
  if (r.diagnostics?.some((d) => /反置|互換|互换|颠倒|顛倒/.test(d))) {
    return true
  }
  return false
})

const reversedCalloutText = computed(() => {
  const r = result.value
  if (!r || !isRolesReversed.value) return ''
  const upChars = r.up_profile?.chars || []
  const dnChars = r.down_profile?.chars || []
  const upTail = upChars.length > 0 ? upChars[upChars.length - 1] : null
  const dnTail = dnChars.length > 0 ? dnChars[dnChars.length - 1] : null
  const upCh = upTail ? (props.script === 'trad' ? upTail.char_trad : upTail.char_simp) : ''
  const dnCh = dnTail ? (props.script === 'trad' ? dnTail.char_trad : dnTail.char_simp) : ''
  if (upCh && dnCh) {
    return uiText(
      `上下聯平仄倒置：當前上聯末字「${upCh}」為平聲、下聯末字「${dnCh}」為仄聲，與近體「上仄下平」定格相反，致契合評分大幅折損。`,
      `上下联平仄倒置：当前上联末字“${upCh}”为平声、下联末字“${dnCh}”为仄声，与近体“上仄下平”定格相反，致契合评分大幅折损。`,
      props.script
    )
  }
  return uiText(
    '上下聯平仄倒置：當前上聯末字為平聲、下聯末字為仄聲，與近體「上仄下平」定格相反，致契合評分大幅折損。',
    '上下联平仄倒置：当前上联末字为平声、下联末字为仄声，与近体“上仄下平”定格相反，致契合评分大幅折损。',
    props.script
  )
})

const refreshedHintText = computed(() => {
  if (refreshedHintKind.value === 'refreshed') {
    return uiText('✓ 已重新品評此聯', '✓ 已重新品评此联', props.script)
  }
  if (refreshedHintKind.value === 'initial') {
    return uiText('✓ 已品評此聯', '✓ 已品评此联', props.script)
  }
  return ''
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
  const hasTailAlert = !r.tail_tone_valid && Boolean(isRolesReversed.value || banner)
  const seen = new Set<string>()
  if (banner) seen.add(banner)
  const out: string[] = []
  for (const raw of r.diagnostics) {
    const trimmed = raw.trim()
    if (tailRaw && trimmed === tailRaw) continue
    if (
      hasTailAlert &&
      (trimmed.includes('失对') ||
        trimmed.includes('失對') ||
        trimmed.includes('同平仄尾') ||
        /反置|互換|互换|颠倒|顛倒/.test(trimmed))
    ) {
      continue
    }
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

const explainCadenceBreaks = computed<number[]>(() => {
  const up = result.value?.up_profile
  if (!up) return []
  return parseCadenceBreaks(up.rhythm_str, up.segments)
})

const explainCadenceRows = computed(() => {
  const r = result.value
  if (!r) return []
  const buildRow = (labelTrad: string, labelSimp: string, p?: ProfileEvent) => {
    if (!p) return null
    const cadence = formatCadenceBadge(p, props.script)
    const selfPair = formatSelfPairBadge(p.self_pair, props.script)
    const capsules = (p.words || []).map((w) => formatWordCapsule(w, props.script))
    if (!cadence && !selfPair && capsules.length === 0) return null
    return {
      sideLabel: uiText(labelTrad, labelSimp, props.script),
      cadence,
      selfPair,
      capsules,
    }
  }
  return [
    buildRow('上聯', '上联', r.up_profile),
    buildRow('下聯', '下联', r.down_profile),
  ].filter((x): x is NonNullable<typeof x> => x !== null)
})

const triLayer = computed(() => {
  if (!result.value) return null
  return resolveTriLayerInfo(result.value)
})

function cellUposInfo(cell: CharGridCell) {
  return resolveUposMatchInfo(cell, props.script)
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
  <div class="tab-panel-body" data-testid="free-evaluator-panel">
    <div class="panel-box">
      <h3 class="section-heading">
        <span>{{ uiText('雙句自由評聯', '双句自由评联', script) }}</span>
        <button type="button" class="secondary-btn" @click="swapLines">
          {{ uiText('⇅ 交換上下聯', '⇅ 交换上下联', script) }}
        </button>
      </h3>

      <form @submit.prevent="runEvaluation('submit')">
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
      <div
        class="panel-box explain-result-panel"
        :class="{
          'explain-pulse-a': pulsePhase === 1,
          'explain-pulse-b': pulsePhase === 2,
          'is-evaluating': loading,
        }"
        data-testid="explain-result-box"
      >
        <div class="card-top-row">
          <div class="rank-score-group">
            <span style="font-size: 0.8rem; font-weight: 700">
              {{ uiText('契合評分', '契合评分', script) }}
            </span>
            <span class="total-score-pill" data-testid="explain-total-score">
              {{ formatScorePoints(formula.score) }} {{ uiText('分', '分', script) }}
            </span>
            <span
              v-if="refreshedHintText"
              class="explain-refreshed-pill"
              role="status"
              data-testid="explain-refreshed-hint"
            >
              {{ refreshedHintText }}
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
              {{ formatDefectBadge(df, script, result) }}
            </span>
          </div>
        </div>

        <!-- Single Deduplicated Tail Tone Alert / Reversed-Role Swap Guidance -->
        <div
          v-if="isRolesReversed"
          class="reversed-role-callout"
          role="status"
          data-testid="explain-tail-diagnostic"
        >
          <div class="reversed-role-body">
            <span class="poetic-badge badge-defect">
              {{ uiText('平仄倒置', '平仄倒置', script) }}
            </span>
            <span>{{ reversedCalloutText }}</span>
          </div>
          <button
            type="button"
            class="swap-reeval-btn"
            :disabled="loading"
            data-testid="explain-swap-reeval-btn"
            @click="swapLines"
          >
            {{ uiText('⇄ 互換上下聯重評', '⇄ 互换上下联重评', script) }}
          </button>
        </div>
        <div
          v-else-if="tailBannerText"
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
          :defects="result.defects"
          :defect-details="result.defect_details"
          :cadence-breaks="explainCadenceBreaks"
        />

        <!-- Upper & Lower Cadence, Phrase Capsules & Self-Pair Strip -->
        <div
          v-if="explainCadenceRows.length > 0"
          class="couplet-cadence-box"
          data-testid="explain-cadence-box"
        >
          <div
            v-for="(row, rIdx) in explainCadenceRows"
            :key="`ex-cad-${rIdx}`"
            class="couplet-cadence-line"
          >
            <strong style="color: var(--text-secondary)">{{ row.sideLabel }}</strong>
            <span
              v-if="row.cadence"
              class="cadence-pill"
              :title="row.cadence.title"
            >
              {{ row.cadence.label }}
            </span>
            <span v-if="row.selfPair" class="self-pair-badge">
              {{ row.selfPair }}
            </span>
            <template v-for="(cap, cIdx) in row.capsules" :key="`excap-${rIdx}-${cIdx}`">
              <span v-if="cIdx > 0" class="word-capsule-sep" aria-hidden="true">·</span>
              <span class="word-capsule">
                <span class="word-capsule-hanzi">{{ cap.text }}</span>
                <span class="word-capsule-tag">（{{ cap.tag }}）</span>
              </span>
            </template>
          </div>
        </div>

        <!-- F / S / ρ Three-Layer Poetics Commentary (對格三層品析) -->
        <div
          v-if="triLayer"
          style="margin-top: 10px"
          data-testid="explain-tri-layer-card"
        >
          <div style="font-size: 0.79rem; font-weight: 700; margin-bottom: 5px; color: var(--text-primary)">
            {{ uiText('對格三層品析', '对格三层品析', script) }}
          </div>
          <div class="tri-layer-list">
            <div class="tri-layer-row" data-testid="explain-tri-layer-form">
              <span class="tri-layer-label">{{ uiText('形式對齊', '形式对齐', script) }}</span>
              <span>{{ script === 'trad' ? triLayer.form_trad : triLayer.form_simp }}</span>
            </div>
            <div class="tri-layer-row" data-testid="explain-tri-layer-relation">
              <span class="tri-layer-label">{{ uiText('句間意脈', '句间意脉', script) }}</span>
              <span>{{ script === 'trad' ? triLayer.relation_trad : triLayer.relation_simp }}</span>
            </div>
            <div class="tri-layer-row" data-testid="explain-tri-layer-reading">
              <span class="tri-layer-label">{{ uiText('字義取讀', '字义取读', script) }}</span>
              <span>{{ script === 'trad' ? triLayer.reading_trad : triLayer.reading_simp }}</span>
            </div>
          </div>

          <div
            v-if="triLayer.borrow_notes && triLayer.borrow_notes.length > 0"
            class="borrow-notes-box"
            data-testid="explain-borrow-notes"
          >
            <div class="borrow-notes-heading">
              {{ uiText('借對雙讀析義（語境本義 ↔ 借音／借義支）', '借对双读析义（语境本义 ↔ 借音／借义支）', script) }}
            </div>
            <div
              v-for="(bn, bIdx) in triLayer.borrow_notes"
              :key="`ex-bn-${bIdx}`"
            >
              <strong>{{ formatBorrowNoteEntry(bn, result, script).prefix }}</strong>
              <span>{{ formatBorrowNoteEntry(bn, result, script).body }}</span>
            </div>
          </div>
        </div>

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
            <div style="display: inline-flex; align-items: center; gap: 4px; flex-wrap: wrap; justify-content: flex-end">
              <template v-if="cell.relation_tag">
                <span
                  v-if="cellUposInfo(cell).level === 'broad'"
                  class="poetic-badge badge-broad-upos"
                  data-testid="explain-upos-match-badge"
                >
                  {{ cellUposInfo(cell).label }}
                </span>
                <span :class="relationBadgeClass(cell.relation_tag)">
                  {{ formatRelationBadge(cell, script) }}
                </span>
              </template>
              <span
                v-else-if="cellUposInfo(cell).level === 'broad'"
                class="poetic-badge badge-broad-upos"
                data-testid="explain-upos-match-badge"
              >
                {{ cellUposInfo(cell).label }}
              </span>
              <span
                v-else-if="cellUposInfo(cell).level === 'exact'"
                class="poetic-badge badge-exact-upos"
                data-testid="explain-upos-match-badge"
              >
                {{ cellUposInfo(cell).label }}
              </span>
              <span
                v-else
                style="font-size: 0.73rem; color: var(--text-muted); white-space: nowrap"
                data-testid="explain-upos-match-badge"
              >
                {{ cellUposInfo(cell).label }}
              </span>
            </div>
          </div>
        </div>

        <div class="poetic-caliber-note" data-testid="explain-gongdui-caliber-note">
          {{
            uiText(
              '註：嚴整「工對」須字位詞品與短語意節兩相勻稱；動、形謂詞或通名、專名跨品相偶者（標淡琥珀色「通對」），悉歸「寬對」通融之格。',
              '注：严整“工对”须字位词品与短语意节两相匀称；动、形谓词或通名、专名跨品相偶者（标淡琥珀色“通对”），悉归“宽对”通融之格。',
              script
            )
          }}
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
