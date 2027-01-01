<script setup lang="ts">
import { computed } from 'vue'
import type { CharGridCell, DefectDetail, ScriptMode } from '../types'
import {
  deriveRepeatConflictsFromGrid,
  formatGridCornerSeal,
  resolveUposMatchInfo,
  toneCharLabel,
  uiText,
} from '../utils/poetics'

const props = defineProps<{
  cells: CharGridCell[]
  script: ScriptMode
  candidateRole: 'up' | 'down' | 'pair'
  defects?: string[]
  defectDetails?: DefectDetail[]
  cadenceBreaks?: number[]
}>()

const verseLen = computed(() => Math.max(props.cells.length, 5))

const repeatInfo = computed(() =>
  deriveRepeatConflictsFromGrid(props.cells, props.defects, props.defectDetails)
)

const cadenceBreakSet = computed(() => new Set(props.cadenceBreaks || []))

function isRepeatConflict(cell: CharGridCell): boolean {
  return Boolean(repeatInfo.value.cells.get(cell.pos)?.conflict)
}

function isUpRepeat(cell: CharGridCell): boolean {
  return Boolean(repeatInfo.value.cells.get(cell.pos)?.upConflict)
}

function isDownRepeat(cell: CharGridCell): boolean {
  return Boolean(repeatInfo.value.cells.get(cell.pos)?.downConflict)
}

function getRepeatTooltip(cell: CharGridCell): string | undefined {
  const st = repeatInfo.value.cells.get(cell.pos)
  if (!st || !st.conflict) return undefined
  const tip = props.script === 'trad' ? st.tooltipTrad : st.tooltipSimp
  return tip || undefined
}

function getUposCellClasses(cell: CharGridCell): Record<string, boolean> {
  const info = resolveUposMatchInfo(cell, props.script)
  if (info.level === 'broad') {
    return { 'matched-broad': true }
  }
  if (info.level === 'exact' || cell.sem_match) {
    return { matched: true, 'matched-exact': true }
  }
  return {}
}

function getUposCellTitle(cell: CharGridCell): string {
  return resolveUposMatchInfo(cell, props.script).label
}
</script>

<template>
  <div
    class="char-alignment-grid"
    :style="{ '--verse-len': String(verseLen) }"
    data-testid="char-alignment-grid"
  >
    <!-- Row 1: Upper & Lower Verse Characters -->
    <div class="grid-row" data-testid="grid-row-chars">
      <div class="grid-row-label">
        <span>{{ uiText('上聯', '上联', script) }}</span>
        <span>{{ uiText('下聯', '下联', script) }}</span>
      </div>
      <div
        v-for="cell in cells"
        :key="`ch-${cell.pos}`"
        class="hanzi-pair-cell"
        :class="{
          'repeat-conflict': isRepeatConflict(cell),
          'cadence-break': cadenceBreakSet.has(cell.pos),
        }"
        :title="getRepeatTooltip(cell)"
        :data-repeat-conflict="isRepeatConflict(cell) ? 'true' : undefined"
        data-testid="grid-char-cell"
      >
        <span
          v-if="isRepeatConflict(cell)"
          class="cell-repeat-seal"
          aria-hidden="true"
        >
          {{ uiText('重', '重', script) }}
        </span>
        <span
          v-if="cell.relation_tag && formatGridCornerSeal(cell.relation_tag, script)"
          class="cell-rel-corner"
          :class="{ 'is-syn': cell.relation_tag === '=' }"
          :title="formatGridCornerSeal(cell.relation_tag, script)?.title"
        >
          {{ formatGridCornerSeal(cell.relation_tag, script)?.text }}
        </span>
        <span
          class="hanzi-up"
          :class="{
            'is-query': candidateRole === 'down',
            'is-repeat-char': isUpRepeat(cell),
          }"
        >
          {{ script === 'trad' ? cell.up_char_trad : cell.up_char_simp }}
        </span>
        <span class="hanzi-divider" aria-hidden="true"></span>
        <span
          class="hanzi-down"
          :class="{
            'is-query': candidateRole === 'up',
            'is-repeat-char': isDownRepeat(cell),
          }"
        >
          {{ script === 'trad' ? cell.down_char_trad : cell.down_char_simp }}
        </span>
      </div>
    </div>

    <!-- Row 2: Classical POS · Semantic Category -->
    <div class="grid-row" data-testid="grid-row-sem">
      <div class="grid-row-label">
        <span>{{ uiText('詞性', '词性', script) }}</span>
        <span>{{ uiText('義類', '义类', script) }}</span>
      </div>
      <div
        v-for="cell in cells"
        :key="`sem-${cell.pos}`"
        class="upos-sem-cell"
        :class="getUposCellClasses(cell)"
        :title="getUposCellTitle(cell)"
        data-testid="grid-upos-cell"
      >
        <span>{{ script === 'trad' ? cell.up_label_trad : cell.up_label_simp }}</span>
        <span>{{ script === 'trad' ? cell.down_label_trad : cell.down_label_simp }}</span>
      </div>
    </div>

    <!-- Row 3: Classical Pingshui Tones (Readable Chinese 平/仄/通) -->
    <div class="grid-row" data-testid="grid-row-tones">
      <div class="grid-row-label">
        <span>{{ uiText('平仄', '平仄', script) }}</span>
      </div>
      <div
        v-for="cell in cells"
        :key="`tone-${cell.pos}`"
        class="tone-cell"
        :class="{ 'tone-matched': cell.tone_match }"
        :title="
          cell.tone_match
            ? uiText('上下平仄相對', '上下平仄相对', script)
            : uiText('此位平仄不論或同聲', '此位平仄不论或同声', script)
        "
      >
        <span>
          {{ toneCharLabel(cell.up_tone, cell.up_tone_symbol) }}·{{
            toneCharLabel(cell.down_tone, cell.down_tone_symbol)
          }}
        </span>
      </div>
    </div>
  </div>
</template>
