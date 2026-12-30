<script setup lang="ts">
import { computed } from 'vue'
import type { CharGridCell, ScriptMode } from '../types'
import { uiText } from '../utils/poetics'

const props = defineProps<{
  cells: CharGridCell[]
  script: ScriptMode
  candidateRole: 'up' | 'down' | 'pair'
}>()

const verseLen = computed(() => Math.max(props.cells.length, 5))

function shortTagSymbol(tag: string): string {
  if (!tag) return ''
  if (tag === '虚字' || tag === '虛字') return uiText('虛', '虚', props.script)
  return tag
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
      >
        <span
          v-if="cell.relation_tag"
          class="cell-rel-corner"
          :class="{ 'is-syn': cell.relation_tag === '=' }"
        >
          {{ shortTagSymbol(cell.relation_tag) }}
        </span>
        <span
          class="hanzi-up"
          :class="{ 'is-query': candidateRole === 'down' }"
        >
          {{ script === 'trad' ? cell.up_char_trad : cell.up_char_simp }}
        </span>
        <span class="hanzi-divider" aria-hidden="true"></span>
        <span
          class="hanzi-down"
          :class="{ 'is-query': candidateRole === 'up' }"
        >
          {{ script === 'trad' ? cell.down_char_trad : cell.down_char_simp }}
        </span>
      </div>
    </div>

    <!-- Row 2: UPOS · Classical Semantic Category -->
    <div class="grid-row" data-testid="grid-row-sem">
      <div class="grid-row-label">
        <span>{{ uiText('詞性', '词性', script) }}</span>
        <span>{{ uiText('義類', '义类', script) }}</span>
      </div>
      <div
        v-for="cell in cells"
        :key="`sem-${cell.pos}`"
        class="upos-sem-cell"
        :class="{ matched: cell.sem_match || cell.upos_match }"
      >
        <span>{{ script === 'trad' ? cell.up_label_trad : cell.up_label_simp }}</span>
        <span>{{ script === 'trad' ? cell.down_label_trad : cell.down_label_simp }}</span>
      </div>
    </div>

    <!-- Row 3: Classical Pingshui Tones (○ Ping / ● Ze / ◎ Dual) -->
    <div class="grid-row" data-testid="grid-row-tones">
      <div class="grid-row-label">
        <span>{{ uiText('平仄', '平仄', script) }}</span>
      </div>
      <div
        v-for="cell in cells"
        :key="`tone-${cell.pos}`"
        class="tone-cell"
        :class="{ 'tone-matched': cell.tone_match }"
      >
        <span>{{ cell.up_tone_symbol }}{{ cell.down_tone_symbol }}</span>
        <span aria-hidden="true">{{ cell.tone_match ? '✓' : '·' }}</span>
      </div>
    </div>
  </div>
</template>
