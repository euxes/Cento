import { expect, test } from '../web/node_modules/@playwright/test'
import { readFileSync } from 'node:fs'

test.describe('Cento M8 Classical Poetics WebUI — CI Gate ⑥ E2E Suite', () => {
  test('1. Client-side validation rejects non-5/7 lengths & non-Hanzi with zero wasted network calls', async ({
    page,
  }) => {
    const pageErrors: string[] = []
    page.on('pageerror', (err) => pageErrors.push(err.message))

    const searchRequests: string[] = []
    page.on('request', (req) => {
      if (req.url().includes('/api/search')) {
        searchRequests.push(req.url())
      }
    })

    await page.goto('/')
    await expect(page.getByRole('heading', { name: /集句 · Cento/ })).toBeVisible()

    const searchInput = page.getByTestId('search-input')

    // 4-char invalid input
    await searchInput.fill('春眠不覺')
    await expect(page.getByTestId('search-validation-prompt')).toContainText('4')
    await page.waitForTimeout(320)
    expect(searchRequests).toHaveLength(0)

    // Punctuation / non-Hanzi invalid input
    await searchInput.fill('天馬，來出月支')
    await expect(page.getByTestId('search-validation-prompt')).toBeVisible()
    await page.waitForTimeout(320)
    expect(searchRequests).toHaveLength(0)

    // Clear input
    await searchInput.fill('')
    await expect(page.getByTestId('search-validation-prompt')).toHaveCount(0)
    expect(pageErrors).toEqual([])
  })

  test('2. Simplified search -> 3-stage SSE -> Top-10 anchor, cross-poem filter, <50ms 0-network sliders, and 0-network alignment inspect', async ({
    page,
  }) => {
    const pageErrors: string[] = []
    page.on('pageerror', (err) => pageErrors.push(err.message))

    await page.goto('/')

    // Query simplified "天马来出月支窟"
    const searchInput = page.getByTestId('search-input')
    await searchInput.fill('天马来出月支窟')
    await page.getByTestId('search-submit-btn').click()

    // Verify SSE profile bar
    const profileBar = page.getByTestId('query-profile-bar')
    await expect(profileBar).toBeVisible()
    await expect(page.getByTestId('inferred-role-badge')).toContainText('仄尾')

    // Verify candidate cards rendered (Top-30 initial window)
    const cards = page.getByTestId('candidate-card')
    await expect(cards.first()).toBeVisible()
    const initialCardCount = await cards.count()
    expect(initialCardCount).toBeGreaterThan(0)
    expect(initialCardCount).toBeLessThanOrEqual(30)

    // Verify "春風飲餞灞陵原" in Top-10 with T3 badge, 3-row character grid, and zero defects
    const top10Count = Math.min(10, initialCardCount)
    let matchedAnchorIndex = -1
    for (let i = 0; i < top10Count; i++) {
      const text = await cards.nth(i).innerText()
      if (text.includes('春風飲餞灞陵原')) {
        matchedAnchorIndex = i
        break
      }
    }
    expect(matchedAnchorIndex).toBeGreaterThanOrEqual(0)

    const anchorCard = cards.nth(matchedAnchorIndex)
    await expect(anchorCard.getByTestId('badge-tier')).toHaveText('唯尾')
    await expect(anchorCard.getByTestId('badge-defect')).toHaveCount(0)
    await expect(anchorCard.getByTestId('grid-row-chars')).toBeVisible()
    await expect(anchorCard.getByTestId('grid-row-sem')).toBeVisible()
    await expect(anchorCard.getByTestId('grid-row-tones')).toBeVisible()

    // Regression check: physical mouse-wheel scrolling works inside the 3-column workbench feed
    const feedBox = await page.locator('.col-feed').boundingBox()
    expect(feedBox).not.toBeNull()
    if (feedBox) {
      await page.mouse.move(feedBox.x + feedBox.width / 2, feedBox.y + Math.min(200, feedBox.height / 2))
      await page.mouse.wheel(0, 520)
      await expect
        .poll(async () => page.locator('.col-feed').evaluate((el) => el.scrollTop))
        .toBeGreaterThan(300)
      await page.mouse.wheel(0, -600)
    }

    // Drag the 3 sliders -> verify <50ms client-side reordering with 0 network requests
    const apiRequestsDuringSliders: string[] = []
    const onReq = (req: { url: () => string }) => {
      if (req.url().includes('/api/')) {
        apiRequestsDuringSliders.push(req.url())
      }
    }
    page.on('request', onReq)

    const elapsedMs = await page.evaluate(() => {
      const t0 = performance.now()
      const setSlider = (testId: string, val: string) => {
        const el = document.querySelector(`[data-testid="${testId}"]`) as HTMLInputElement
        el.value = val
        el.dispatchEvent(new Event('input', { bubbles: true }))
      }
      setSlider('slider-alpha', '0.85')
      setSlider('slider-wt', '1.80')
      setSlider('slider-wd', '1.60')
      return performance.now() - t0
    })

    expect(elapsedMs).toBeLessThan(50)
    await expect(page.getByTestId('val-alpha')).toContainText('85%')
    await expect(page.getByTestId('val-wt')).toHaveText('嚴守格律')
    await expect(page.getByTestId('val-wd')).toHaveText('嚴避重意')

    // Reset sliders back to calibrated defaults (still 0 network calls)
    await page.getByTestId('reset-weights-btn').click()
    expect(apiRequestsDuringSliders).toHaveLength(0)
    page.off('request', onReq)

    // Click a candidate card -> verify 0 alignment/search network requests + full poem context loaded cleanly
    const targetCard = initialCardCount > 1 ? cards.nth(1) : cards.nth(0)
    const alignmentRequests: string[] = []
    const onInspectReq = (req: { url: () => string }) => {
      if (req.url().includes('/api/search') || req.url().includes('/api/explain')) {
        alignmentRequests.push(req.url())
      }
    }
    page.on('request', onInspectReq)

    await targetCard.click()
    await expect(page.getByTestId('alignment-breakdown')).toBeVisible()
    await expect(page.getByTestId('formula-breakdown')).toBeVisible()
    expect(alignmentRequests).toHaveLength(0)
    page.off('request', onInspectReq)

    // Wait for poem context (/api/line/{id}) to finish rendering full poem lines
    await expect(page.getByTestId('poem-context-box').locator('.poem-line-item').first()).toBeVisible()

    // Re-clicking the first card uses cached poem detail -> 0 total network requests!
    if (initialCardCount > 1) {
      const zeroCacheReqs: string[] = []
      const onCachedReq = (req: { url: () => string }) => {
        if (req.url().includes('/api/')) zeroCacheReqs.push(req.url())
      }
      page.on('request', onCachedReq)
      await cards.nth(0).click()
      await expect(page.getByTestId('alignment-breakdown')).toBeVisible()
      expect(zeroCacheReqs).toHaveLength(0)
      page.off('request', onCachedReq)
    }

    // Test "僅看異篇集句" ON (default) vs OFF on regulated couplet "無邊落木蕭蕭下"
    await searchInput.fill('無邊落木蕭蕭下')
    await page.getByTestId('search-submit-btn').click()
    await expect(cards.first()).toBeVisible()

    const crossPoemToggle = page.getByTestId('toggle-cross-poem')
    await expect(crossPoemToggle).toHaveAttribute('aria-checked', 'true')
    await expect(page.getByTestId('badge-same-poem')).toHaveCount(0)

    // Toggle OFF -> original pair "不盡長江袞袞來" (or "滾滾來") appears with gold `原配` badge (0 network calls)
    await crossPoemToggle.click()
    await expect(crossPoemToggle).toHaveAttribute('aria-checked', 'false')
    await expect(page.getByTestId('badge-same-poem').first()).toHaveText('原配')
    await expect(page.getByTestId('candidate-list')).toContainText(/不盡長江[袞滾]{2}來/)

    expect(pageErrors).toEqual([])
  })

  test('3. Free Couplet Evaluator (自由評聯器): 全句合掌, 反對, 疑似合掌, and 無情對', async ({
    page,
  }) => {
    await page.goto('/')
    await page.getByTestId('tab-explain').click()

    const upInput = page.getByTestId('explain-up-input')
    const downInput = page.getByTestId('explain-down-input')
    const submitBtn = page.getByTestId('explain-submit-btn')
    const resultBox = page.getByTestId('explain-result-box')

    // Case A: Double-negation propositional equivalence -> 全句合掌
    await upInput.fill('獨有英雄驅虎豹')
    await downInput.fill('更無豪傑怕熊羆')
    await submitBtn.click()
    await expect(resultBox).toBeVisible()
    await expect(resultBox.getByTestId('explain-badge-defect')).toContainText(['全句合掌'])

    // Case B: Antithetical masterpiece -> 反對 (zero 全句合掌)
    await upInput.fill('身無彩鳳雙飛翼')
    await downInput.fill('心有靈犀一點通')
    await submitBtn.click()
    await expect(resultBox.getByTestId('explain-badge-style')).toContainText(['反對'])
    await expect(resultBox).not.toContainText('全句合掌')

    // Case C: Borderline classic -> 疑似合掌 ONLY (never 全句合掌)
    await upInput.fill('蟬噪林逾靜')
    await downInput.fill('鳥鳴山更幽')
    await submitBtn.click()
    await expect(resultBox.getByTestId('explain-badge-defect')).toContainText(['疑似合掌'])
    await expect(resultBox).not.toContainText('全句合掌')

    // Case D: Wuqing couplet -> 無情對
    await upInput.fill('三星白蘭地')
    await downInput.fill('五月黃梅天')
    await submitBtn.click()
    await expect(resultBox.getByTestId('explain-badge-style')).toContainText(['無情對'])
  })

  test('4. Traditional/Simplified switch, Dark/Light themes, and LocalStorage Cento Basket export', async ({
    page,
  }) => {
    await page.goto('/')

    // Trigger a quick search via preset pill
    await page.getByTestId('search-preset-pill').first().click()
    const firstCard = page.getByTestId('candidate-card').first()
    await expect(firstCard).toBeVisible()

    // Save first couplet to Cento Basket
    await firstCard.getByTestId('card-basket-btn').click()
    await expect(page.getByTestId('basket-count')).toHaveText('1')

    // Open Basket tab, add custom note, and verify persistence across reload
    await page.getByTestId('tab-basket').click()
    const noteInput = page.getByTestId('basket-note-input').first()
    await noteInput.fill('集句試作題記')

    await page.reload()
    await expect(page.getByTestId('basket-count')).toHaveText('1')
    await page.getByTestId('tab-basket').click()
    await expect(page.getByTestId('basket-note-input').first()).toHaveValue('集句試作題記')

    // Verify Markdown export download
    const downloadPromise = page.waitForEvent('download')
    await page.getByTestId('export-md-btn').click()
    const download = await downloadPromise
    expect(download.suggestedFilename()).toMatch(/\.md$/)
    const dlPath = await download.path()
    if (dlPath) {
      const mdContent = readFileSync(dlPath, 'utf-8')
      expect(mdContent).toContain('集句試作題記')
    }

    // Switch Traditional -> Simplified view
    await page.getByTestId('script-btn-simp').click()
    await expect(page.locator('html')).toHaveAttribute('lang', 'zh-Hans')
    await expect(page.getByTestId('tab-explain')).toContainText('自由评联')

    // Switch back to Canonical Traditional
    await page.getByTestId('script-btn-trad').click()
    await expect(page.locator('html')).toHaveAttribute('lang', 'zh-Hant')
    await expect(page.getByTestId('tab-explain')).toContainText('自由評聯')

    // Toggle Light Rice-Paper (#fbf8f1) <-> Dark Ink-Stone (#141619)
    await expect(page.locator('html')).toHaveAttribute('data-theme', 'light')
    await page.getByTestId('theme-toggle').click()
    await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark')
    const darkBg = await page.evaluate(() => getComputedStyle(document.body).backgroundColor)
    expect(darkBg).toBe('rgb(20, 22, 25)')

    await page.getByTestId('theme-toggle').click()
    await expect(page.locator('html')).toHaveAttribute('data-theme', 'light')
  })

  test('5. Rapid query replacement aborts stale SSE stream cleanly and surfaces HTTP errors without swallowing', async ({
    page,
  }) => {
    const pageErrors: string[] = []
    page.on('pageerror', (err) => pageErrors.push(err.message))

    await page.goto('/')

    const searchInput = page.getByTestId('search-input')
    // Fire first search and immediately supersede with second search (AbortController mid-flight)
    await searchInput.fill('天馬來出月支窟')
    await page.getByTestId('search-submit-btn').click()
    await searchInput.fill('中巴之東巴東山')
    await page.getByTestId('search-submit-btn').click()

    await expect(page.getByTestId('inferred-role-badge')).toContainText('平尾')
    await expect(page.getByTestId('candidate-card').first()).toBeVisible()

    // Verify backend HTTP 500/400 error is surfaced to user via alert banner (never swallowed)
    await page.route('**/api/explain**', async (route) => {
      await route.fulfill({
        status: 503,
        contentType: 'application/json',
        body: JSON.stringify({
          error: 'engine_busy',
          message: '精排佇列繁忙，請稍後再試',
          detail: {},
        }),
      })
    })
    await page.getByTestId('tab-explain').click()
    await page.getByTestId('explain-up-input').fill('山光悅鳥性')
    await page.getByTestId('explain-down-input').fill('潭影空人心')
    await page.getByTestId('explain-submit-btn').click()
    await expect(page.getByTestId('explain-error')).toContainText('精排佇列繁忙')
    await page.unroute('**/api/explain**')

    expect(pageErrors).toEqual([])
  })

  test('6. Origin couplet reference card, repetition topology gate, and interactive poetic feedback rescan', async ({
    page,
  }) => {
    const pageErrors: string[] = []
    page.on('pageerror', (err) => pageErrors.push(err.message))

    await page.goto('/')
    const searchInput = page.getByTestId('search-input')

    // Clean any preexisting feedback on test query
    await page.request.delete('/api/feedback?query=中巴之東巴東山')

    // A) `高人以饮为忙事` shows Du Mu's original couplet card even with "僅看異篇集句" ON
    await searchInput.fill('高人以饮为忙事')
    await page.getByTestId('search-submit-btn').click()
    const origCard = page.getByTestId('origin-couplet-card')
    await expect(origCard).toBeVisible()
    await expect(origCard).toContainText('浮世除詩盡強名')
    await origCard.getByTestId('inspect-origin-couplet-btn').click()
    await expect(page.getByTestId('alignment-breakdown')).toContainText('浮')

    // B) `中巴之东巴东山` ranks `負秦況有秦有司` at #1, shows repetition notice, and supports interactive feedback rescan
    await searchInput.fill('中巴之东巴东山')
    await page.getByTestId('search-submit-btn').click()

    const cards = page.getByTestId('candidate-card')
    await expect(cards.first()).toContainText('負秦況有秦有司')
    await expect(page.getByTestId('topo-summary-banner')).toBeVisible()

    // Public strict-topo toggle alone (`0` user feedback) MUST NOT show the personal feedback banner ([P1-8])
    await page.getByTestId('toggle-strict-topo-btn').click()
    await expect(page.getByTestId('toggle-strict-topo-btn')).toContainText('顯示全部候選')
    await expect(page.getByTestId('feedback-active-bar')).toHaveCount(0)
    await page.getByTestId('toggle-strict-topo-btn').click()
    await expect(page.getByTestId('toggle-strict-topo-btn')).toContainText('僅看同格複字句')

    // Endorse #1 as positive benchmark (`佳對`) -> badge `★ 已認佳對`, whole-card highlight & active feedback banner appear
    await cards.first().getByTestId('card-feedback-up-btn').click()
    await expect(page.getByTestId('feedback-active-bar')).toBeVisible()
    await expect(cards.first().getByTestId('badge-endorsed')).toHaveText('★ 已認佳對')
    await expect(cards.first()).toHaveClass(/endorsed-card/)

    // Critique #2 as `未應重字` -> triggers strict topology rescan removing non-repeating candidates
    if ((await cards.count()) > 1) {
      await cards.nth(1).getByTestId('card-feedback-down-btn').click()
      await cards.nth(1).getByTestId('fb-reason-topo_mismatch').click()
      await expect(page.getByTestId('toggle-strict-topo-btn')).toContainText('顯示全部候選')
    }

    // Switching query immediately clears stale feedback banner before new stream finishes ([P1-9])
    await searchInput.fill('高人以飲為忙事')
    await expect(page.getByTestId('feedback-active-bar')).toHaveCount(0)
    await expect(page.getByTestId('origin-couplet-card')).toContainText('浮世除詩盡強名', { timeout: 15_000 })

    // Return to `中巴之東巴東山`, verify edit-then-revert recovers active feedback banner ([R2-P1-4]), then reset
    await searchInput.fill('中巴之東巴東山')
    await expect(page.getByTestId('feedback-active-bar')).toBeVisible({ timeout: 15_000 })
    await searchInput.fill('中巴之東巴東山山')
    await expect(page.getByTestId('feedback-active-bar')).toHaveCount(0)
    await searchInput.fill('中巴之東巴東山')
    await expect(page.getByTestId('feedback-active-bar')).toBeVisible({ timeout: 15_000 })
    await page.getByTestId('reset-feedback-btn').click()
    await expect(page.getByTestId('feedback-active-bar')).toHaveCount(0)

    expect(pageErrors).toEqual([])
  })

  test('7. Search history persistence & script sync, Free Evaluator re-evaluation feedback, and reversed-role one-click swap', async ({
    page,
  }) => {
    const pageErrors: string[] = []
    page.on('pageerror', (err) => pageErrors.push(err.message))

    await page.goto('/')
    await page.evaluate(() => localStorage.removeItem('cento_search_history_v1'))
    await page.reload()

    await expect(page.getByTestId('search-history-bar')).toHaveCount(0)

    const searchInput = page.getByTestId('search-input')

    // (a) Search two queries (using simplified input) -> deduplicated newest-first history persisted in active script
    await searchInput.fill('高人以饮为忙事')
    await page.getByTestId('search-submit-btn').click()
    await expect(page.getByTestId('query-profile-bar')).toBeVisible()
    await expect(page.getByTestId('candidate-card').first()).toBeVisible()

    await searchInput.fill('鸟鸣山更幽')
    await page.getByTestId('search-submit-btn').click()
    await expect(page.getByTestId('inferred-role-badge')).toContainText('平尾')
    await expect(page.getByTestId('candidate-card').first()).toBeVisible()

    const historyBar = page.getByTestId('search-history-bar')
    await expect(historyBar).toBeVisible()
    const historyPills = page.getByTestId('search-history-pill')
    await expect(historyPills).toHaveCount(2)
    // Default view is Canonical Traditional
    await expect(historyPills.nth(0)).toHaveText('鳥鳴山更幽')
    await expect(historyPills.nth(1)).toHaveText('高人以飲為忙事')

    // Switching Traditional <-> Simplified updates every history pill & heading immediately
    await page.getByTestId('script-btn-simp').click()
    await expect(historyBar).toContainText('最近寻对')
    await expect(historyPills.nth(0)).toHaveText('鸟鸣山更幽')
    await expect(historyPills.nth(1)).toHaveText('高人以饮为忙事')

    await page.getByTestId('script-btn-trad').click()
    await expect(historyBar).toContainText('最近尋對')
    await expect(historyPills.nth(0)).toHaveText('鳥鳴山更幽')
    await expect(historyPills.nth(1)).toHaveText('高人以飲為忙事')

    // Reloading browser preserves search history cleanly
    await page.reload()
    await expect(page.getByTestId('search-history-bar')).toBeVisible()
    await expect(page.getByTestId('search-history-pill')).toHaveCount(2)
    await expect(page.getByTestId('search-history-pill').nth(1)).toHaveText('高人以飲為忙事')

    // Clicking a history pill fills input, runs search immediately, and promotes it to index 0
    await page.getByTestId('search-history-pill').nth(1).click()
    await expect(searchInput).toHaveValue('高人以飲為忙事')
    await expect(page.getByTestId('origin-couplet-card')).toContainText('浮世除詩盡強名')
    await expect(page.getByTestId('search-history-pill').nth(0)).toHaveText('高人以飲為忙事')

    // (b) Send selected candidate to Free Couplet Evaluator -> clicking "品評此聯" surfaces visible refresh feedback
    await page.getByTestId('candidate-card').first().click()
    await page.getByTestId('send-to-explain-btn').click()

    const resultBox = page.getByTestId('explain-result-box')
    await expect(resultBox).toBeVisible()
    await expect(page.getByTestId('explain-refreshed-hint')).toHaveCount(0)

    await page.getByTestId('explain-submit-btn').click()
    await expect(page.getByTestId('explain-refreshed-hint')).toContainText('已重新品評此聯')

    const initialScoreText = await page.getByTestId('explain-total-score').innerText()
    const parsedInitialScore = Number.parseFloat(initialScoreText)
    expect(parsedInitialScore).toBeLessThanOrEqual(100.0)

    // (c) Reversed upper/lower couplet surfaces prominent callout + one-click swap & re-evaluation
    const upInput = page.getByTestId('explain-up-input')
    const downInput = page.getByTestId('explain-down-input')
    await upInput.fill('浮世除詩盡強名')
    await downInput.fill('暮年作吏寧長策')
    await page.getByTestId('explain-submit-btn').click()

    const tailDiag = page.getByTestId('explain-tail-diagnostic')
    await expect(tailDiag).toBeVisible()
    const swapBtn = tailDiag.getByTestId('explain-swap-reeval-btn')
    await expect(swapBtn).toBeVisible()

    const reversedScore = Number.parseFloat(
      await page.getByTestId('explain-total-score').innerText()
    )

    // Click one-click swap & re-evaluate -> lines swap, tail_tone_valid restored (tail alert disappears), score recovers <= 100.0
    await swapBtn.click()
    await expect(upInput).toHaveValue('暮年作吏寧長策')
    await expect(downInput).toHaveValue('浮世除詩盡強名')
    await expect(page.getByTestId('explain-tail-diagnostic')).toHaveCount(0)

    const restoredScore = Number.parseFloat(
      await page.getByTestId('explain-total-score').innerText()
    )
    expect(restoredScore).toBeGreaterThan(reversedScore)
    expect(restoredScore).toBeLessThanOrEqual(100.0)

    // Remove single history item via `×`, then clear remaining history and verify persistence across reload
    await page.getByTestId('remove-search-history-pill').first().click()
    await expect(page.getByTestId('search-history-pill')).toHaveCount(1)
    await page.getByTestId('clear-search-history-btn').click()
    await expect(page.getByTestId('search-history-bar')).toHaveCount(0)
    await page.reload()
    await expect(page.getByTestId('search-history-bar')).toHaveCount(0)

    expect(pageErrors).toEqual([])
  })

  test('8. v0.4.0 Poetics Overhaul: non-parallel origin couplet distinction, cadence & phrase capsules, repeat position badges, 3-tier UPOS & tri-layer commentary', async ({
    page,
  }) => {
    const pageErrors: string[] = []
    page.on('pageerror', (err) => pageErrors.push(err.message))

    await page.goto('/')
    const searchInput = page.getByTestId('search-input')

    // (a) Issue #8 Bug 4: Non-parallel prose origin couplet (`黃鶴一去不復返 / 白雲千載空悠悠`)
    // shows pale-ink reference styling & `散行非對仗` badge WITHOUT misleading percentage score
    await searchInput.fill('黄鹤一去不复返')
    await page.getByTestId('search-submit-btn').click()

    const origCard = page.getByTestId('origin-couplet-card')
    await expect(origCard).toBeVisible()
    await expect(origCard).toContainText('白雲千載空悠悠')
    await expect(origCard).toHaveAttribute('data-origin-parallel', 'false')
    await expect(origCard).toHaveClass(/is-non-parallel/)
    await expect(origCard).toContainText('原詩本聯（散行非對仗 · 僅供出處參照）')
    await expect(origCard.getByTestId('origin-non-parallel-badge')).toHaveText('散行非對仗')
    await expect(origCard.getByTestId('origin-couplet-score')).toHaveCount(0)

    // Clicking "賞析原聯" still opens per-character details & tri-layer card in right inspector
    await origCard.getByTestId('inspect-origin-couplet-btn').click()
    await expect(page.getByTestId('alignment-breakdown')).toBeVisible()
    await expect(page.getByTestId('tri-layer-card')).toBeVisible()
    await expect(page.getByTestId('gongdui-caliber-note')).toContainText('工對')

    // (b) Issue #7 Suggestion 1: Cadence (`意節 2-2-3`), word/phrase capsules (`使君` · `家世` · `舊湖海`), and `當句自對`
    await searchInput.fill('使君家世舊湖海')
    await page.getByTestId('search-submit-btn').click()
    await expect(page.getByTestId('candidate-card').first()).toBeVisible()

    const profileBar = page.getByTestId('query-profile-bar')
    await expect(profileBar.getByTestId('profile-cadence-pill')).toContainText('2-2-3')
    const wordsBar = profileBar.getByTestId('profile-words-bar')
    await expect(wordsBar).toBeVisible()
    await expect(wordsBar).toContainText('使君')
    await expect(wordsBar).toContainText('家世')
    await expect(wordsBar).toContainText('舊湖海')
    await expect(page.getByTestId('inspector-cadence-box')).toContainText('使君')

    // Query with intra-line self-pairing (`花明月暗籠輕霧`) displays `當句自對` seal
    await searchInput.fill('花明月暗籠輕霧')
    await page.getByTestId('search-submit-btn').click()
    await expect(page.getByTestId('profile-self-pair-badge')).toContainText('自對')

    // (c) Issue #8 Bug 6 & Bug 7 + Issue #7 Suggestions 3 & 4 in Free Couplet Evaluator
    await page.getByTestId('tab-explain').click()
    const upInput = page.getByTestId('explain-up-input')
    const downInput = page.getByTestId('explain-down-input')
    const submitBtn = page.getByTestId('explain-submit-btn')
    const resultBox = page.getByTestId('explain-result-box')

    // Cross-position repeat (`撥草瞻風尋劍客 / 尋章摘句老鵰蟲`) -> exact position badge `異位重字：尋（上5/下1）` & grid conflict highlight
    await upInput.fill('撥草瞻風尋劍客')
    await downInput.fill('尋章摘句老鵰蟲')
    await submitBtn.click()
    await expect(resultBox).toBeVisible()
    await expect(
      resultBox.getByTestId('explain-badge-defect').filter({ hasText: '異位重字：尋（上5/下1）' })
    ).toHaveCount(1)
    const conflictCells = resultBox.locator('[data-testid="grid-char-cell"][data-repeat-conflict="true"]')
    await expect(conflictCells).toHaveCount(2)
    await expect(conflictCells.first()).toHaveAttribute('title', /尋/)

    // `別易會難無可奈 / 履堅抱節有誰如` -> NO false `反對`, shows 3-tier UPOS (`詞性相稱` + `虛詞通對`) & caliber note
    await upInput.fill('別易會難無可奈')
    await downInput.fill('履堅抱節有誰如')
    await submitBtn.click()
    await expect(resultBox).not.toContainText('反對')
    await expect(
      resultBox.getByTestId('explain-upos-match-badge').filter({ hasText: '詞性相稱' }).first()
    ).toBeVisible()
    await expect(
      resultBox.getByTestId('explain-upos-match-badge').filter({ hasText: '虛詞通對' }).first()
    ).toBeVisible()
    await expect(resultBox.getByTestId('explain-gongdui-caliber-note')).toContainText('寬對')

    // Du Mu errata couplet (`千里暮山重疊翠 / 一溪寒水淺深清`) -> `工對` + tail color `謂詞通對`
    await upInput.fill('千里暮山重疊翠')
    await downInput.fill('一溪寒水淺深清')
    await submitBtn.click()
    await expect(resultBox.getByTestId('explain-badge-style')).toContainText(['工對'])
    await expect(
      resultBox.getByTestId('explain-upos-match-badge').filter({ hasText: '謂詞通對' }).first()
    ).toBeVisible()

    // Borrowed parallelism (`馬驕珠汗落 / 胡舞白題斜`) -> `借對` badge + F/S/ρ `對格三層品析` + deduplicated dual-reading `borrow_notes`
    await upInput.fill('馬驕珠汗落')
    await downInput.fill('胡舞白題斜')
    await submitBtn.click()
    await expect(resultBox.getByTestId('explain-badge-style')).toContainText(['借對'])
    const triCard = resultBox.getByTestId('explain-tri-layer-card')
    await expect(triCard).toBeVisible()
    await expect(triCard.getByTestId('explain-tri-layer-form')).toContainText('形式對齊')
    await expect(triCard.getByTestId('explain-tri-layer-relation')).toContainText('句間意脈')
    await expect(triCard.getByTestId('explain-tri-layer-reading')).toContainText('字義取讀')
    const borrowBox = triCard.getByTestId('explain-borrow-notes')
    await expect(borrowBox).toBeVisible()
    const singleBorrowText = await borrowBox.innerText()
    expect(singleBorrowText).toContain('上聯第3字「珠」：')
    expect(singleBorrowText.split('上聯第3字「珠」：').length - 1).toBe(1)

    // Simplified toggle syncs tri-layer & borrow dual-reading notes seamlessly
    await page.getByTestId('script-btn-simp').click()
    await expect(triCard.getByTestId('explain-tri-layer-form')).toContainText('形式对齐')
    await expect(triCard.getByTestId('explain-tri-layer-relation')).toContainText('句间意脉')
    await expect(triCard.getByTestId('explain-tri-layer-reading')).toContainText('字义取读')
    const simpBorrowText = await borrowBox.innerText()
    expect(simpBorrowText).toContain('上联第3字「珠」：')
    expect(simpBorrowText.split('上联第3字「珠」：').length - 1).toBe(1)
    await page.getByTestId('script-btn-trad').click()

    // Disyllabic borrowed parallelism (`酒債尋常行處有 / 人生七十古來稀`) -> multi-char span `上聯第3–4字「尋常」：` without duplicate prefix
    await upInput.fill('酒債尋常行處有')
    await downInput.fill('人生七十古來稀')
    await submitBtn.click()
    await expect(triCard.getByTestId('explain-borrow-notes')).toContainText('上聯第3–4字「尋常」：')
    const disyllabicBorrowText = await triCard.getByTestId('explain-borrow-notes').innerText()
    expect(disyllabicBorrowText.split('上聯第3–4字「尋常」：').length - 1).toBe(1)
    expect(disyllabicBorrowText).not.toContain('上聯「尋常」：')

    // Errata variant source bilingual sync (`全唐詩卷522校勘（底本訛作情）` <-> `全唐诗卷522校勘（底本讹作情）`)
    await searchInput.fill('千里暮山重疊翠')
    await page.getByTestId('search-submit-btn').click()
    await page.getByTestId('origin-couplet-card').getByTestId('inspect-origin-couplet-btn').click()
    const variantsBox = page.getByTestId('line-variants-box')
    await expect(variantsBox).toContainText('全唐詩卷522校勘（底本訛作情）')
    await page.getByTestId('script-btn-simp').click()
    await expect(variantsBox).toContainText('全唐诗卷522校勘（底本讹作情）')
    await page.getByTestId('script-btn-trad').click()

    expect(pageErrors).toEqual([])
  })

  test('9. Endorsed couplet whole-card highlight, "只看已標佳對 (N)" filter & jump-to-#32, in-place scroll stability, and one-click undo toast', async ({
    page,
  }) => {
    const pageErrors: string[] = []
    page.on('pageerror', (err) => pageErrors.push(err.message))

    await page.goto('/')
    await page.request.delete('/api/feedback?query=山光悅鳥性')

    const searchInput = page.getByTestId('search-input')
    await searchInput.fill('山光悅鳥性')
    await page.getByTestId('search-submit-btn').click()

    const cards = page.getByTestId('candidate-card')
    await expect(cards.first()).toBeVisible()

    // Expand beyond Top-30 if available so we can endorse a deep card (e.g. #32)
    const expandBtn = page.getByTestId('expand-all-btn')
    if ((await expandBtn.count()) > 0) {
      await expandBtn.click()
    }
    const totalCount = await cards.count()
    expect(totalCount).toBeGreaterThan(5)
    const targetIdx = totalCount >= 32 ? 31 : Math.max(4, totalCount - 2)
    const targetCard = cards.nth(targetIdx)
    const targetLineId = await targetCard.getAttribute('data-line-id')
    expect(targetLineId).toBeTruthy()

    // Scroll `.col-feed` so targetCard sits cleanly in the middle of the viewport
    await page.evaluate((lineId) => {
      const feed = document.querySelector('.col-feed') as HTMLElement
      const el = feed.querySelector(`[data-line-id="${lineId}"]`) as HTMLElement
      if (feed && el) {
        const feedRect = feed.getBoundingClientRect()
        const elRect = el.getBoundingClientRect()
        feed.scrollTop += elRect.top - feedRect.top - 180
      }
    }, targetLineId)

    const beforeTop = await page
      .locator(`[data-testid="candidate-card"][data-line-id="${targetLineId}"]`)
      .evaluate((el) => el.getBoundingClientRect().top)

    // Click "佳對" -> card rank jumps due to +0.06 boost + backend rescan, yet viewport position stays anchored!
    await page
      .locator(`[data-testid="candidate-card"][data-line-id="${targetLineId}"]`)
      .getByTestId('card-feedback-up-btn')
      .click()

    const anchoredCard = page.locator(
      `[data-testid="candidate-card"][data-line-id="${targetLineId}"]`
    )
    await expect(anchoredCard).toHaveClass(/endorsed-card/)
    await expect(anchoredCard.getByTestId('badge-endorsed')).toHaveText('★ 已認佳對')
    await expect(page.getByTestId('feedback-undo-toast')).toBeVisible()

    const afterTop = await anchoredCard.evaluate((el) => el.getBoundingClientRect().top)
    expect(Math.abs(afterTop - beforeTop)).toBeLessThanOrEqual(16)

    // Toggle "★ 只看已標佳對 (1)" -> pins only the endorsed card at #1
    const endorsedFilterBtn = page.getByTestId('toggle-endorsed-only-btn')
    await expect(endorsedFilterBtn).toContainText('只看已標佳對 (1)')
    await endorsedFilterBtn.click()
    await expect(endorsedFilterBtn).toHaveAttribute('aria-pressed', 'true')
    await expect(cards).toHaveCount(1)
    await expect(cards.first()).toHaveAttribute('data-line-id', targetLineId!)

    // Untoggle "★ 只看已標佳對 (1)" -> restores full list; scroll to top & test "定位至已標佳對"
    await endorsedFilterBtn.click()
    await expect(endorsedFilterBtn).toHaveAttribute('aria-pressed', 'false')
    expect(await cards.count()).toBeGreaterThan(1)

    await page.evaluate(() => {
      const feed = document.querySelector('.col-feed') as HTMLElement
      if (feed) feed.scrollTop = 0
    })
    await page.getByTestId('jump-to-endorsed-btn').click()
    await expect(anchoredCard).toHaveClass(/selected/)

    // Click "撤銷" on the floating undo toast -> reverts endorsement cleanly
    await page.getByTestId('feedback-undo-btn').click()
    await expect(page.getByTestId('feedback-undo-toast')).toHaveCount(0)
    await expect(page.getByTestId('toggle-endorsed-only-btn')).toHaveCount(0)

    await page.request.delete('/api/feedback?query=山光悅鳥性')
    expect(pageErrors).toEqual([])
  })
})
