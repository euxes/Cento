"""Yingkui Lvsui (《瀛奎律髓》四庫全書本 49 卷) 5-gram sliding-window anchoring & variant extraction (§3.2)."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

from cento.corpus.normalizer import is_pure_cjk_hanzi, normalize_traditional

MAX_ANCHOR_EDIT_DISTANCE: int = 4
_GROUP_CONTINUATION_MAX_DISTANCE: int = 6

_PROSE_MARKERS: tuple[str, ...] = (
    "此詩", "老杜", "山谷", "后山", "簡齋", "誠齋", "東坡",
    "三四", "五六", "一聯", "起句", "末句", "句法", "詩話",
    "以為", "所謂", "先生", "不可", "如此", "何耶", "云爾",
    "者也", "而已", "蓋謂", "然則", "嘗謂", "予謂",
)

_CHINESE_DIGITS = frozenset("一二三四五六七八九十百零又")


@dataclass(slots=True)
class CorpusPoemWindow:
    """An 8-line (40-char or 56-char) window from `corpus.sqlite` for 5-gram anchoring."""

    poem_id: int
    author: str
    title: str
    text: str
    line_ids: tuple[int | None, ...]
    line_texts: tuple[str, ...]


@dataclass(slots=True)
class LvsuiPoemRecord:
    """Extracted poem and Fang Hui commentary from Siku Quanshu Yingkui Lvsui."""

    lvsui_id: int
    volume: int
    category: str
    meter: int
    title: str
    author: str
    raw_text: str
    matched_poem_id: int | None
    edit_distance: int | None
    fanghui_comment: str


@dataclass(slots=True, frozen=True)
class LineVariantRecord:
    """Character-level textual variant between Siku Quanshu Yingkui Lvsui and main corpus."""

    line_id: int
    source: str
    variant_text: str
    diff_positions: str  # JSON list of 0-based differing character indices


class FiveGramPoemIndex:
    """In-memory 5-gram inverted index over 40-char (5-lv) and 56-char (7-lv) corpus windows."""

    def __init__(self) -> None:
        self.windows_40: list[CorpusPoemWindow] = []
        self.windows_56: list[CorpusPoemWindow] = []
        self.inv_40: dict[str, list[int]] = defaultdict(list)
        self.inv_56: dict[str, list[int]] = defaultdict(list)

    def add_poem_clauses(
        self,
        poem_id: int,
        author: str,
        title: str,
        clause_entries: list[tuple[int | None, str]],
    ) -> None:
        """Index contiguous 8-line windows of uniform 5-char or 7-char clauses."""
        for meter, target_len, store, inv in (
            (5, 40, self.windows_40, self.inv_40),
            (7, 56, self.windows_56, self.inv_56),
        ):
            filtered = [(lid, txt) for lid, txt in clause_entries if len(txt) == meter]
            if len(filtered) < 8:
                continue
            for start in range(0, len(filtered) - 7):
                slice_8 = filtered[start : start + 8]
                concat = "".join(txt for _, txt in slice_8)
                if len(concat) != target_len:
                    continue
                wid = len(store)
                store.append(
                    CorpusPoemWindow(
                        poem_id=poem_id,
                        author=author,
                        title=title,
                        text=concat,
                        line_ids=tuple(lid for lid, _ in slice_8),
                        line_texts=tuple(txt for _, txt in slice_8),
                    )
                )
                # Index overlapping 5-grams every 2 chars + exact line starts
                seen_grams: set[str] = set()
                for pos in range(0, target_len - 4):
                    if pos % 2 == 0 or pos % meter == 0:
                        gram = concat[pos : pos + 5]
                        if gram not in seen_grams and is_pure_cjk_hanzi(gram):
                            seen_grams.add(gram)
                            inv[gram].append(wid)

    def match(
        self,
        candidate_text: str,
        meter: int,
        hint_author: str = "",
        max_distance: int = _GROUP_CONTINUATION_MAX_DISTANCE,
    ) -> tuple[CorpusPoemWindow, int] | None:
        """Find best matching corpus window within `max_distance` Levenshtein distance."""
        inv = self.inv_40 if meter == 5 else self.inv_56
        store = self.windows_40 if meter == 5 else self.windows_56

        hits: Counter[int] = Counter()
        for pos in range(0, len(candidate_text) - 4):
            gram = candidate_text[pos : pos + 5]
            if "□" in gram:
                continue
            posting = inv.get(gram)
            if posting and len(posting) < 800:
                for wid in posting:
                    hits[wid] += 1

        if not hits:
            return None

        best_win: CorpusPoemWindow | None = None
        best_dist = max_distance + 1
        best_author_match = False

        for wid, _ in hits.most_common(35):
            win = store[wid]
            dist = bounded_edit_distance(candidate_text, win.text, max_distance)
            if dist > max_distance:
                continue
            author_ok = bool(hint_author and (hint_author in win.author or win.author in hint_author))
            if dist < best_dist or (dist == best_dist and author_ok and not best_author_match):
                best_dist = dist
                best_win = win
                best_author_match = author_ok
                if dist == 0 and author_ok:
                    break

        if best_win is None:
            return None
        return best_win, best_dist


def bounded_edit_distance(a: str, b: str, max_d: int = 6) -> int:
    """Compute Levenshtein edit distance bounded by `max_d` (treating `□` as 1 substitution)."""
    if a == b:
        return 0
    if len(a) == len(b):
        hd = sum(1 for ca, cb in zip(a, b) if ca != cb)
        if hd <= 2:
            return hd
    la, lb = len(a), len(b)
    if abs(la - lb) > max_d:
        return max_d + 1

    prev = list(range(lb + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * lb
        row_min = i
        for j, cb in enumerate(b, 1):
            cost = 0 if (ca == cb and ca != "□") else 1
            val = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
            curr[j] = val
            if val < row_min:
                row_min = val
        if row_min > max_d:
            return max_d + 1
        prev = curr
    return prev[lb]


def _clean_wikitext_line(raw_line: str) -> str:
    """Strip Siku Quanshu Wikitext templates while preserving 1-char width for `{{SKchar|...}}`."""
    line = re.sub(r"<集部[^>]*>", "", raw_line)
    line = re.sub(r"</?(?:onlyinclude|poem)>", "", line)
    line = re.sub(r"\{\{SKQS (?:header|footer)[^}]*\}\}", "", line)
    line = re.sub(r"\{\{SKchar\|\d+\}\}", "□", line)
    line = re.sub(r"\{\{SK anchor\|([^|}]+)\}\}", r"\1", line)
    line = re.sub(r"\{\{YL\|([^|}]+)\}\}", r"\1", line)
    line = re.sub(r"\{\{SK notes\|[^}]*\}\}", "", line)
    line = re.sub(r"\{\{[^}]*\}\}", "", line)
    return normalize_traditional(line)


def _extract_volume_category(lines: list[str]) -> str:
    """Extract the thematic category name (e.g. `登覽類`, `傷悼類`) from a volume header."""
    for raw_ln in lines[:25]:
        cleaned = _clean_wikitext_line(raw_ln)
        compact = re.sub(r"[\s\u3000]+", "", cleaned)
        if not compact:
            continue
        m = re.search(r"方回編([^\s\u3000]{2,6}類)$", compact)
        if m:
            return m.group(1)
        if compact.endswith("類") and 2 <= len(compact) <= 6 and not compact.startswith("總集"):
            return compact
    return "雜類"


def _is_meter_header_only(cleaned_stripped: str, meter_word: str) -> bool:
    """Check whether a line with a `五言`/`七言` section marker contains only header/preface text."""
    compact = re.sub(r"[\s\u3000]+", "", cleaned_stripped)
    if compact == meter_word or compact.endswith(meter_word):
        return True
    if compact.startswith(meter_word):
        tail = compact[len(meter_word) :]
        if tail and all(ch in _CHINESE_DIGITS for ch in tail):
            return True
    return False


def extract_lvsui_and_variants(
    lvsui_json_path: Path,
    poem_index: FiveGramPoemIndex,
    max_match_distance: int = MAX_ANCHOR_EDIT_DISTANCE,
) -> tuple[list[LvsuiPoemRecord], list[LineVariantRecord]]:
    """Parse all 49 volumes of Siku Quanshu Yingkui Lvsui, anchor poem boundaries via 5-gram
    sliding windows, separate Fang Hui's prose commentary, and collect textual variants (§3.2).
    """
    pages: dict[str, str] = json.loads(lvsui_json_path.read_text(encoding="utf-8"))

    lvsui_records: list[LvsuiPoemRecord] = []
    variant_records: list[LineVariantRecord] = []
    seen_variants: set[tuple[int, str, str]] = set()

    for vol in range(1, 50):
        page_key = f"瀛奎律髓 (四庫全書本)/卷{vol:02d}"
        if page_key not in pages:
            alt_key = f"瀛奎律髓_(四庫全書本)/卷{vol:02d}"
            if alt_key in pages:
                page_key = alt_key
            else:
                raise KeyError(f"Missing Wikisource Yingkui Lvsui volume {vol:02d}")

        raw_vol = re.sub(r"<!--.*?-->", "", pages[page_key], flags=re.S)
        raw_lines = raw_vol.splitlines()
        category = _extract_volume_category(raw_lines)

        meter = 5
        in_poems = False
        pending_title = ""
        current_author = "佚名"
        last_record_idx: int | None = None

        for raw_ln in raw_lines:
            norm_raw = normalize_traditional(raw_ln)

            if re.search(r"(?:\{\{SK anchor\|)?五言[^}]*\}*\s*\{\{SK notes\|[^}]*首", norm_raw):
                meter = 5
                in_poems = True
                pending_title = ""
                last_record_idx = None
                chk = _clean_wikitext_line(raw_ln).strip(" \t\u3000")
                if _is_meter_header_only(chk, "五言"):
                    continue

            if re.search(r"(?:\{\{SK anchor\|)?七言[^}]*\}*\s*\{\{SK notes\|[^}]*首", norm_raw):
                meter = 7
                in_poems = True
                pending_title = ""
                last_record_idx = None
                chk = _clean_wikitext_line(raw_ln).strip(" \t\u3000")
                if _is_meter_header_only(chk, "七言"):
                    continue

            cleaned = _clean_wikitext_line(raw_ln)
            stripped = cleaned.strip(" \t\u3000")
            if not stripped:
                continue
            if stripped.startswith("欽定四庫全書") or stripped.startswith("瀛奎律髓卷"):
                continue
            if stripped == category:
                continue
            if not in_poems:
                continue

            # Handle inline trailing switch (e.g. Vol 21 "...枯瘦甚矣七言")
            trailing_switch_7 = False
            if meter == 5 and stripped.endswith("七言") and len(stripped) > 40:
                trailing_switch_7 = True
                stripped = stripped[:-2].rstrip(" \t\u3000")

            win_len = 40 if meter == 5 else 56
            pure = re.sub(r"[\s\u3000]+", "", stripped)
            pure_no_circle = pure.replace("○", "")

            # Short lines (< win_len): either a `<title>   <author>` header, a sub-title, or short commentary
            if len(pure_no_circle) < win_len:
                cols = [
                    col.replace("\u3000", "").strip()
                    for col in re.split(r"\u3000{2,}", stripped)
                    if col.strip()
                ]
                if len(cols) >= 2 and 1 <= len(cols[-1]) <= 6:
                    pending_title = cols[0]
                    current_author = cols[-1]
                elif len(pure_no_circle) <= 24 and not any(pm in pure_no_circle for pm in _PROSE_MARKERS):
                    pending_title = pure_no_circle
                elif last_record_idx is not None:
                    prev_c = lvsui_records[last_record_idx].fanghui_comment
                    lvsui_records[last_record_idx].fanghui_comment = (
                        f"{prev_c}\n{pure}".strip() if prev_c else pure
                    )
                if trailing_switch_7:
                    meter = 7
                    pending_title = ""
                    last_record_idx = None
                continue

            # Long unpunctuated block (>= win_len): slide fixed-length window from offset 0
            pos = 0
            group_poems: list[tuple[str, CorpusPoemWindow | None, int | None]] = []
            while pos + win_len <= len(pure_no_circle):
                chunk = pure_no_circle[pos : pos + win_len]
                hit = poem_index.match(
                    chunk,
                    meter=meter,
                    hint_author=current_author,
                    max_distance=_GROUP_CONTINUATION_MAX_DISTANCE,
                )
                if hit is not None:
                    win_obj, dist = hit
                    group_poems.append((chunk, win_obj, dist))
                    pos += win_len
                elif pos == 0 and pending_title and not any(pm in chunk for pm in _PROSE_MARKERS):
                    # Poem immediately following a recognized title line, absent from Tang/Song main corpus
                    group_poems.append((chunk, None, None))
                    pos += win_len
                else:
                    break

            if group_poems:
                comment_tail = pure_no_circle[pos:].strip("○ ")
                base_title = pending_title or (
                    group_poems[0][1].title if group_poems[0][1] is not None else "無題"
                )
                total_in_group = len(group_poems)

                for g_idx, (poem_raw, matched_win, raw_dist) in enumerate(group_poems):
                    title_for_rec = (
                        f"{base_title}（其{g_idx + 1}）" if total_in_group > 1 else base_title
                    )
                    author_for_rec = (
                        current_author
                        if current_author and current_author != "佚名"
                        else (matched_win.author if matched_win is not None else "佚名")
                    )

                    # Strict §3.2 gate: anchor match requires edit_distance <= max_match_distance (4)
                    if matched_win is not None and raw_dist is not None and raw_dist <= max_match_distance:
                        matched_pid: int | None = matched_win.poem_id
                        final_dist: int | None = raw_dist
                        # Record per-line character-level textual variants
                        for line_slot in range(8):
                            lv_line = poem_raw[line_slot * meter : (line_slot + 1) * meter]
                            corp_lid = matched_win.line_ids[line_slot]
                            corp_ltxt = matched_win.line_texts[line_slot]
                            if (
                                corp_lid is not None
                                and len(lv_line) == meter
                                and len(corp_ltxt) == meter
                                and lv_line != corp_ltxt
                                and is_pure_cjk_hanzi(lv_line)
                            ):
                                diffs = [
                                    c_idx
                                    for c_idx, (ca, cb) in enumerate(zip(lv_line, corp_ltxt))
                                    if ca != cb
                                ]
                                if diffs:
                                    src = f"瀛奎律髓·卷{vol:02d}"
                                    vkey = (corp_lid, src, lv_line)
                                    if vkey not in seen_variants:
                                        seen_variants.add(vkey)
                                        variant_records.append(
                                            LineVariantRecord(
                                                line_id=corp_lid,
                                                source=src,
                                                variant_text=lv_line,
                                                diff_positions=json.dumps(diffs),
                                            )
                                        )
                    else:
                        matched_pid = None
                        final_dist = None

                    # Attach Fang Hui's group/poem commentary cleanly
                    rec = LvsuiPoemRecord(
                        lvsui_id=len(lvsui_records),
                        volume=vol,
                        category=category,
                        meter=meter,
                        title=title_for_rec,
                        author=author_for_rec,
                        raw_text=poem_raw,
                        matched_poem_id=matched_pid,
                        edit_distance=final_dist,
                        fanghui_comment=comment_tail if g_idx == total_in_group - 1 else "",
                    )
                    lvsui_records.append(rec)
                    last_record_idx = len(lvsui_records) - 1

                # If multi-poem group had trailing shared commentary, share it across siblings too
                if total_in_group > 1 and comment_tail:
                    for back in range(total_in_group):
                        lvsui_records[len(lvsui_records) - 1 - back].fanghui_comment = comment_tail

                pending_title = ""
            else:
                # Standalone multi-sentence prose commentary paragraph (e.g. post-poem or section critique)
                if last_record_idx is not None:
                    prev_c = lvsui_records[last_record_idx].fanghui_comment
                    lvsui_records[last_record_idx].fanghui_comment = (
                        f"{prev_c}\n{pure}".strip() if prev_c else pure
                    )

            if trailing_switch_7:
                meter = 7
                pending_title = ""
                last_record_idx = None

    return lvsui_records, variant_records
