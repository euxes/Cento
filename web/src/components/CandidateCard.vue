<script setup lang="ts">
import { computed } from 'vue'
import type { RankedCandidate, ScriptMode } from '../types'
import {
  formatPoeticTag,
  formatScorePoints,
  formatTierLabel,
  formatTierTitle,
  isSuspectDefect,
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
}>()

const emit = defineEmits<{
  select: [candidate: RankedCandidate]
  toggleBasket: [candidate: RankedCandidate]
}>()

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
    :class="{ selected }"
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
          {{ formatPoeticTag(df, script) }}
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
  </article>
</template>
