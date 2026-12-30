<script setup lang="ts">
import { ref } from 'vue'
import type { BasketItem, ScriptMode } from '../types'
import {
  downloadTextFile,
  formatBasketJson,
  formatBasketMarkdown,
  formatBasketTxt,
  formatSingleCoupletCopy,
} from '../utils/exportBasket'
import {
  formatPoeticTag,
  formatTierLabel,
  formatTierTitle,
  isSuspectDefect,
  normalizeDynastyLabel,
  uiText,
} from '../utils/poetics'

const props = defineProps<{
  items: BasketItem[]
  script: ScriptMode
}>()

const emit = defineEmits<{
  updateNote: [id: string, note: string]
  removeItem: [id: string]
  clearAll: []
}>()

const copiedId = ref<string | null>(null)
const confirmClear = ref(false)

async function copyText(text: string, markerId: string): Promise<void> {
  try {
    await navigator.clipboard.writeText(text)
  } catch {
    const area = document.createElement('textarea')
    area.value = text
    document.body.appendChild(area)
    area.select()
    document.execCommand('copy')
    document.body.removeChild(area)
  }
  copiedId.value = markerId
  setTimeout(() => {
    if (copiedId.value === markerId) copiedId.value = null
  }, 1500)
}

function handleExport(kind: 'md' | 'txt' | 'json'): void {
  if (props.items.length === 0) return
  const stamp = new Date().toISOString().slice(0, 10)
  if (kind === 'md') {
    downloadTextFile(
      `cento-couplets-${stamp}.md`,
      formatBasketMarkdown(props.items, props.script),
      'text/markdown'
    )
  } else if (kind === 'txt') {
    downloadTextFile(
      `cento-couplets-${stamp}.txt`,
      formatBasketTxt(props.items, props.script),
      'text/plain'
    )
  } else {
    downloadTextFile(
      `cento-couplets-${stamp}.json`,
      formatBasketJson(props.items),
      'application/json'
    )
  }
}

function confirmClearAll(): void {
  confirmClear.value = false
  emit('clearAll')
}
</script>

<template>
  <div class="tab-panel-body" data-testid="basket-panel">
    <div class="panel-box">
      <div class="section-heading">
        <span>
          {{ uiText('集句籃詩箋', '集句篮诗笺', script) }}（{{ items.length }}）
        </span>
        <div v-if="items.length > 0" style="display: inline-flex; gap: 5px">
          <template v-if="confirmClear">
            <button
              type="button"
              class="secondary-btn"
              style="color: var(--badge-defect-fg); border-color: var(--badge-defect-border)"
              @click="confirmClearAll"
            >
              {{ uiText('確認清空', '确认清空', script) }}
            </button>
            <button
              type="button"
              class="secondary-btn"
              @click="confirmClear = false"
            >
              {{ uiText('取消', '取消', script) }}
            </button>
          </template>
          <button
            v-else
            type="button"
            class="secondary-btn"
            @click="confirmClear = true"
          >
            {{ uiText('清空', '清空', script) }}
          </button>
        </div>
      </div>

      <div
        v-if="items.length > 0"
        style="display: flex; flex-wrap: wrap; gap: 6px; margin-top: 6px"
      >
        <button
          type="button"
          class="secondary-btn"
          data-testid="copy-all-basket-btn"
          @click="copyText(formatBasketTxt(items, script), '__ALL__')"
        >
          {{
            copiedId === '__ALL__'
              ? uiText('✓ 已複製全部', '✓ 已复制全部', script)
              : uiText('複製全部', '复制全部', script)
          }}
        </button>
        <button
          type="button"
          class="secondary-btn"
          data-testid="export-txt-btn"
          @click="handleExport('txt')"
        >
          {{ uiText('下載詩箋', '下载诗笺', script) }}
        </button>
        <button
          type="button"
          class="secondary-btn"
          data-testid="export-md-btn"
          @click="handleExport('md')"
        >
          {{ uiText('下載文稿', '下载文稿', script) }}
        </button>
        <button
          type="button"
          class="secondary-btn"
          data-testid="export-json-btn"
          @click="handleExport('json')"
        >
          {{ uiText('備份收藏', '备份收藏', script) }}
        </button>
      </div>

      <p
        v-else
        style="margin: 4px 0 0; font-size: 0.83rem; color: var(--text-secondary); line-height: 1.65"
      >
        {{
          uiText(
            '集句籃尚無收藏。於檢索結果或自由評聯中點擊「+ 收入集句籃」，即可收錄心儀佳對、批註創作題記並下載詩箋。',
            '集句篮尚无收藏。于检索结果或自由评联中点击“+ 收入集句篮”，即可收录心仪佳对、批注创作题记并下载诗笺。',
            script
          )
        }}
      </p>
    </div>

    <div
      v-for="item in items"
      :key="item.id"
      class="panel-box"
      data-testid="basket-item"
    >
      <div
        style="
          font-family: var(--font-serif);
          font-size: 1.06rem;
          font-weight: 700;
          margin-bottom: 6px;
        "
      >
        <div>{{ script === 'trad' ? item.upTrad : item.upSimp }}</div>
        <div>{{ script === 'trad' ? item.downTrad : item.downSimp }}</div>
      </div>

      <div class="badges-wrap" style="margin-bottom: 6px">
        <span
          class="poetic-badge badge-tier"
          :title="formatTierTitle(item.tier, script)"
        >
          {{ formatTierLabel(item.tier, script) }}
        </span>
        <span
          v-for="st in item.styles"
          :key="`bs-st-${st}`"
          class="poetic-badge badge-style"
        >
          {{ formatPoeticTag(st, script) }}
        </span>
        <span
          v-for="df in item.defects"
          :key="`bs-df-${df}`"
          class="poetic-badge"
          :class="isSuspectDefect(df) ? 'badge-suspect' : 'badge-defect'"
        >
          {{ formatPoeticTag(df, script) }}
        </span>
      </div>

      <div
        v-if="item.authorTrad || item.titleTrad"
        style="font-size: 0.78rem; color: var(--text-secondary); margin-bottom: 8px"
      >
        [{{ normalizeDynastyLabel(item.dynasty, script) }}]
        {{ script === 'trad' ? item.authorTrad : item.authorSimp }}
        <template v-if="item.titleTrad">
          《{{ script === 'trad' ? item.titleTrad : item.titleSimp }}》
        </template>
      </div>

      <div style="margin-bottom: 8px">
        <label
          :for="`note-${item.id}`"
          style="display: block; font-size: 0.74rem; color: var(--text-muted); margin-bottom: 2px"
        >
          {{ uiText('創作題記', '创作题记', script) }}
        </label>
        <input
          :id="`note-${item.id}`"
          type="text"
          class="verse-input"
          style="font-family: var(--font-sans); font-size: 0.82rem; padding: 5px 8px; letter-spacing: normal"
          :value="item.note"
          :placeholder="uiText('批註集句靈感或贈答題記…', '批注集句灵感或赠答题记…', script)"
          data-testid="basket-note-input"
          @input="emit('updateNote', item.id, ($event.target as HTMLInputElement).value)"
        />
      </div>

      <div style="display: flex; justify-content: flex-end; gap: 6px">
        <button
          type="button"
          class="secondary-btn"
          data-testid="basket-copy-btn"
          @click="copyText(formatSingleCoupletCopy(item, script), item.id)"
        >
          {{
            copiedId === item.id
              ? uiText('✓ 已複製', '✓ 已复制', script)
              : uiText('複製詩聯', '复制诗联', script)
          }}
        </button>
        <button
          type="button"
          class="secondary-btn"
          data-testid="basket-remove-btn"
          @click="emit('removeItem', item.id)"
        >
          {{ uiText('移除', '移除', script) }}
        </button>
      </div>
    </div>
  </div>
</template>
