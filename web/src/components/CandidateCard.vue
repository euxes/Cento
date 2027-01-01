<script setup lang="ts">
import { computed, ref } from 'vue'
import type { FeedbackReason, FeedbackVerdict, RankedCandidate, ScriptMode } from '../types'
import {
  formatDefectBadge,
  formatPoeticTag,
  formatScorePoints,
  formatTierLabel,
  formatTierTitle,
  isSuspectDefect,
  NEGATIVE_FEEDBACK_OPTIONS,
  normalizeDynastyLabel,
  uiText,
} from '../utils/poetics'
import CharAlignmentGrid from './CharAlignmentGrid.vue'

const props = defineProps<{
  candidate: RankedCandidate
  rank: number
  script: ScriptMode
  selected: boolean
  inBasket: boolean
  feedbackPending?: boolean
}>()

const emit = defineEmits<{
  select: [candidate: RankedCandidate]
  toggleBasket: [candidate: RankedCandidate]
  feedback: [candidate: RankedCandidate, verdict: FeedbackVerdict, reason?: FeedbackReason]
}>()

const showCritiqueDrawer = ref(false)

function handleEndorseUp(): void {
  showCritiqueDrawer.value = false
  const nextVerdict: FeedbackVerdict = props.candidate.feedback_verdict === 'up' ? 'clear' : 'up'
  emit('feedback', props.candidate, nextVerdict, 'good_match')
}

function handlePickNegativeReason(reason: FeedbackReason): void {
  showCritiqueDrawer.value = false
  emit('feedback', props.candidate, 'down', reason)
}

const displayPoints = computed(() => formatScorePoints(props.candidate.live_score))

const scoreBarWidth = computed(() => {
  const pts = Math.max(0, Math.min(100, Number(displayPoints.value)))
  return `${Math.round(pts)}%`
})

const displayAuthor = computed(() =>
  props.script === 'trad'
    ? props.candidate.author
    : props.candidate.author_simp || props.candidate.author
)

const displayTitle = computed(() =>
  props.script === 'trad'
    ? props.candidate.title
    : props.candidate.title_simp || props.candidate.title
)

const displayDynasty = computed(() =>
  normalizeDynastyLabel(props.candidate.dynasty, props.script)
)
</script>

<template>
  <article
    class="candidate-card"
    :class="{ selected, 'endorsed-card': candidate.feedback_verdict === 'up' }"
    tabindex="0"
    :aria-label="`${uiText('候選第', '候选第', script)} ${rank} ${uiText('副', '副', script)} ${script === 'trad' ? candidate.text_trad : candidate.text_simp}`"
    data-testid="candidate-card"
    :data-line-id="candidate.line_id"
    @click="emit('select', candidate)"
    @keydown.enter.self="emit('select', candidate)"
  >
    <div class="card-top-row">
      <div class="rank-score-group">
        <span class="rank-num">#{{ rank }}</span>
        <span
          class="total-score-pill"
          :title="uiText('對仗契合度評分（滿分 100）', '对仗契合度评分（满分 100）', script)"
          data-testid="card-live-score"
        >
          {{ displayPoints }} {{ uiText('分', '分', script) }}
        </span>
        <div class="mini-score-track" aria-hidden="true">
          <div class="mini-score-fill" :style="{ width: scoreBarWidth }"></div>
        </div>
      </div>

      <div class="badges-wrap">
        <span
          v-if="candidate.feedback_verdict === 'up'"
          class="poetic-badge badge-endorsed-seal"
          data-testid="badge-endorsed"
        >
          ★ {{ uiText('已認佳對', '已认佳对', script) }}
        </span>

        <span
          v-if="candidate.is_same_poem"
          class="poetic-badge badge-orig"
          data-testid="badge-same-poem"
        >
          {{ uiText('原配', '原配', script) }}
        </span>

        <span
          v-for="st in candidate.styles"
          :key="`st-${st}`"
          class="poetic-badge badge-style"
          data-testid="badge-style"
        >
          {{ formatPoeticTag(st, script) }}
        </span>

        <span
          class="poetic-badge badge-tier"
          :title="formatTierTitle(candidate.tier, script)"
          data-testid="badge-tier"
        >
          {{ formatTierLabel(candidate.tier, script) }}
        </span>

        <span
          v-for="df in candidate.defects"
          :key="`df-${df}`"
          class="poetic-badge"
          :class="isSuspectDefect(df) ? 'badge-suspect' : 'badge-defect'"
          data-testid="badge-defect"
        >
          {{ formatDefectBadge(df, script, candidate) }}
        </span>
      </div>
    </div>

    <div class="couplet-headline" data-testid="card-couplet-headline">
      <span
        class="couplet-clause"
        :class="{ 'is-query-clause': candidate.candidate_role === 'down' }"
      >{{ script === 'trad' ? candidate.up_text_trad : candidate.up_text_simp }}</span>
      <span aria-hidden="true">，</span>
      <span
        class="couplet-clause"
        :class="{ 'is-query-clause': candidate.candidate_role === 'up' }"
      >{{ script === 'trad' ? candidate.down_text_trad : candidate.down_text_simp }}</span>
      <span aria-hidden="true">。</span>
    </div>

    <CharAlignmentGrid
      :cells="candidate.char_grid"
      :script="script"
      :candidate-role="candidate.candidate_role"
      :defects="candidate.defects"
      :defect-details="candidate.defect_details"
    />

    <div class="card-footer-row">
      <div
        class="source-citation"
        :title="`[${displayDynasty}] ${displayAuthor}《${displayTitle}》`"
      >
        <span>
          [{{ displayDynasty }}] {{ displayAuthor }}《{{ displayTitle }}》
        </span>
        <span v-if="candidate.has_variant" class="variant-seal" data-testid="badge-variant">
          {{ uiText('異文', '异文', script) }}
        </span>
      </div>

      <div class="card-actions-group">
        <button
          type="button"
          class="fb-btn"
          :class="{ 'active-up': candidate.feedback_verdict === 'up' }"
          :disabled="feedbackPending"
          :title="
            uiText(
              '立為佳對標尺，循此句格深挖同類好句（再點可取消）',
              '立为佳对标尺，循此句格深挖同类好句（再点可取消）',
              script
            )
          "
          data-testid="card-feedback-up-btn"
          @click.stop="handleEndorseUp"
        >
          {{
            candidate.feedback_verdict === 'up'
              ? uiText('✓ 佳對', '✓ 佳对', script)
              : uiText('佳對', '佳对', script)
          }}
        </button>

        <button
          type="button"
          class="fb-btn"
          :class="{ 'active-down': showCritiqueDrawer }"
          :disabled="feedbackPending"
          :title="
            uiText(
              '指出失對病灶並隱去此句，即時重尋更合律之佳句',
              '指出失对病灶并隐去此句，即时重寻更合律之佳句',
              script
            )
          "
          data-testid="card-feedback-down-btn"
          @click.stop="showCritiqueDrawer = !showCritiqueDrawer"
        >
          {{ uiText('失對', '失对', script) }}
        </button>

        <button
          type="button"
          class="basket-add-btn"
          :class="{ saved: inBasket }"
          data-testid="card-basket-btn"
          @click.stop="emit('toggleBasket', candidate)"
        >
          {{
            inBasket
              ? uiText('✓ 已在集句籃', '✓ 已在集句篮', script)
              : uiText('+ 收入集句籃', '+ 收入集句篮', script)
          }}
        </button>
      </div>
    </div>

    <div
      v-if="showCritiqueDrawer"
      class="fb-reason-drawer"
      data-testid="card-feedback-drawer"
      @click.stop
    >
      <span style="color: var(--text-secondary); font-weight: 600">
        {{ uiText('請點選失對之處（即時重尋）：', '请点选失对之处（即时重寻）：', script) }}
      </span>
      <div class="fb-reason-pills">
        <button
          v-for="opt in NEGATIVE_FEEDBACK_OPTIONS"
          :key="opt.reason"
          type="button"
          class="fb-reason-pill"
          :title="script === 'trad' ? opt.hintTrad : opt.hintSimp"
          :data-testid="`fb-reason-${opt.reason}`"
          @click.stop="handlePickNegativeReason(opt.reason)"
        >
          {{ script === 'trad' ? opt.labelTrad : opt.labelSimp }}
        </button>
        <button
          type="button"
          class="fb-btn"
          style="padding: 2px 7px"
          @click.stop="showCritiqueDrawer = false"
        >
          {{ uiText('收起', '收起', script) }}
        </button>
      </div>
    </div>
  </article>
</template>
