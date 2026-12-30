"""Duiyun Gold Parser (§4.1): Shenglv Qimeng, Liweng Duiyun, and Xunmeng Pianju.

Parses classical Traditional Chinese rhyme-book parallelisms across mixed clause types:
- 1-char explicit (`雲對雨`), 2-char explicit (`晚照對晴空`), 3-char explicit/implicit (`三尺劍，六鈞弓`)
- 4-char parallelisms (`東風淡淡，曉日濛濛`, or first half of 11-char fan couplets)
- 5-char & 7-char sentence-level gold couplets (`struct_score = 3`, including 7-char halves of 4+7 fan couplets)
- ~260 classical Chinese antonym seed pairs for antithesis scoring & Cilin `=` hard-exclusion (§1.2 Rule 2).

Strictly enforces the 50% rhyme-page parity split on `訓蒙駢句`:
- Even indices (`rhyme_idx % 2 == 0`, 15 pages) -> training & dictionary tables
- Odd indices (`rhyme_idx % 2 == 1`, 15 pages) -> held-out blind test (`xunmeng_holdout_pairs`),
  with exact unordered-pair deduplication ensuring ZERO leakage into `gold_couplets` or `same_class_pairs`.
"""

from __future__ import annotations

import concurrent.futures
import json
import re
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from cento.constants import (
    DATASETS_DIR,
    EXTERNAL_DATA_DIR,
    FORBIDDEN_T2S_COLLAPSE_PAIRS,
)

# Canonical 30 Pingshui Ping-tone rhyme subpage order (0..29), shared with @profile-nlp (#12)
RHYME_30: tuple[str, ...] = (
    # 上平十五韵 (0..14)
    "東一", "冬二", "江三", "支四", "微五",
    "魚六", "虞七", "齊八", "佳九", "灰十",
    "真十一", "文十二", "元十三", "寒十四", "刪十五",
    # 下平十五韵 (15..29)
    "先一", "蕭二", "肴三", "豪四", "歌五",
    "麻六", "陽七", "庚八", "青九", "蒸十",
    "尤十一", "侵十二", "覃十三", "鹽十四", "咸十五",
)

# Strict variant-only normalization to Canonical Traditional Chinese (§3.1 Rule 2: NO t2s!)
_VARIANT_CHAR_MAP: dict[str, str] = {
    "峯": "峰",
    "疎": "疏",
    "裡": "裏",
    "迴": "回",
    "箇": "個",
    "麪": "麵",
    "絃": "弦",
    "鍊": "煉",
    "脣": "唇",
    "邨": "村",
    "凮": "風",
    "嵗": "歲",
    "葢": "蓋",
    "叙": "敘",
    "卧": "臥",
    "烟": "煙",
    "妆": "妝",
    "粧": "妝",
    "畱": "留",
    "畧": "略",
    "羣": "群",
    "衆": "眾",
    "衞": "衛",
    "雞": "雞",
    "鷄": "雞",
    "鬭": "鬥",
    "體": "體",
    "躰": "體",
    "巖": "巖",
    "嵓": "巖",
    "岩": "巖",
    "花": "花",
    "華": "華",
}
_VARIANT_TRANS = str.maketrans(_VARIANT_CHAR_MAP)

_HANZI_RE = re.compile(r"^[\u4e00-\u9fff\u3400-\u4dbf]+$")

# Curated high-purity classical Chinese antonym / opposite-polarity seeds (~265 pairs).
# Excludes mere coordinate nouns (mountain/water, flower/bird) so antithesis & Cilin `=`
# hard-exclusion (§1.2 Rule 2) operate strictly on genuine semantic opposition.
_CLASSICAL_ANTONYM_SEEDS: tuple[tuple[str, str], ...] = (
    # Core Duiyun & §1.2 / §4.1 explicit anchors
    ("貧", "富"), ("塞", "通"), ("沿", "革"), ("異", "同"), ("來", "去"),
    ("去", "往"), ("有", "無"), ("動", "靜"), ("虛", "實"), ("出", "入"),
    ("明", "暗"), ("淡", "濃"), ("冷", "暖"), ("炎", "涼"), ("寒", "暑"),
    ("升", "降"), ("浮", "沉"), ("進", "退"), ("存", "亡"), ("興", "廢"),
    ("得", "失"), ("成", "敗"), ("榮", "辱"), ("貴", "賤"), ("真", "假"),
    ("真", "偽"), ("是", "非"), ("善", "惡"), ("美", "醜"), ("喜", "憂"),
    ("悲", "歡"), ("離", "合"), ("聚", "散"), ("開", "闔"), ("闢", "闔"),
    # Motion, direction & spatial opposition
    ("往", "來"), ("往", "還"), ("往", "返"), ("去", "留"), ("歸", "去"),
    ("迎", "送"), ("迎", "避"), ("追", "逃"), ("驅", "怕"), ("飛", "潛"),
    ("俯", "仰"), ("行", "止"), ("坐", "臥"), ("起", "伏"), ("起", "落"),
    ("登", "降"), ("墜", "升"), ("漲", "落"), ("沉", "浮"), ("沒", "出"),
    ("前", "後"), ("左", "右"), ("上", "下"), ("高", "低"), ("高", "下"),
    ("內", "外"), ("表", "裏"), ("東", "西"), ("南", "北"), ("遠", "近"),
    ("深", "淺"), ("長", "短"), ("寬", "窄"), ("廣", "狹"), ("闊", "狹"),
    ("厚", "薄"), ("大", "小"), ("多", "少"), ("重", "輕"), ("輕", "重"),
    ("向", "背"), ("順", "逆"), ("順", "違"), ("縱", "橫"), ("曲", "直"),
    ("方", "圓"), ("斜", "正"), ("偏", "正"), ("本", "末"), ("首", "尾"),
    ("頭", "尾"), ("頂", "底"), ("中", "外"), ("彼", "此"),
    # Temporal, life & state cycle opposition
    ("古", "今"), ("今", "昔"), ("新", "舊"), ("先", "後"), ("始", "終"),
    ("早", "晚"), ("朝", "夕"), ("朝", "暮"), ("晨", "暮"), ("晨", "昏"),
    ("旦", "暮"), ("晝", "夜"), ("晝", "宵"), ("夙", "夜"), ("晦", "明"),
    ("晴", "雨"), ("陰", "晴"), ("陰", "陽"), ("乾", "坤"), ("寒", "暖"),
    ("溫", "涼"), ("涼", "熱"), ("寒", "溫"), ("生", "死"), ("生", "滅"),
    ("生", "殺"), ("老", "少"), ("老", "幼"), ("長", "幼"), ("壽", "夭"),
    ("榮", "枯"), ("開", "謝"), ("開", "落"), ("凋", "發"), ("盛", "衰"),
    ("興", "亡"), ("興", "衰"), ("存", "滅"), ("存", "廢"), ("成", "毀"),
    ("建", "毀"), ("立", "破"), ("治", "亂"), ("安", "危"), ("安", "險"),
    ("平", "險"), ("夷", "險"), ("泰", "否"), ("窮", "通"), ("窮", "達"),
    # Polarity, cognition, emotion & action opposition
    ("呼", "吸"), ("吐", "納"), ("吞", "吐"), ("呼", "應"), ("問", "答"),
    ("取", "捨"), ("棄", "取"), ("予", "奪"), ("與", "奪"), ("賜", "奪"),
    ("買", "賣"), ("借", "還"), ("攻", "守"), ("戰", "和"), ("擒", "縱"),
    ("張", "弛"), ("屈", "伸"), ("伸", "屈"), ("開", "閉"), ("鎖", "開"),
    ("塞", "開"), ("通", "阻"), ("合", "分"), ("分", "合"), ("增", "減"),
    ("加", "減"), ("損", "益"), ("盈", "虛"), ("滿", "損"), ("消", "長"),
    ("得", "喪"), ("獲", "失"), ("勝", "敗"), ("勝", "負"), ("贏", "輸"),
    ("賞", "罰"), ("賞", "誅"), ("褒", "貶"), ("抑", "揚"), ("譽", "毀"),
    ("吉", "凶"), ("禍", "福"), ("利", "害"), ("恩", "怨"), ("恩", "仇"),
    ("愛", "憎"), ("親", "疏"), ("喜", "怒"), ("悲", "喜"), ("愁", "喜"),
    ("苦", "樂"), ("憂", "樂"), ("哀", "樂"), ("笑", "啼"), ("哭", "笑"),
    ("醉", "醒"), ("夢", "醒"), ("迷", "悟"), ("覺", "迷"), ("忘", "記"),
    ("動", "止"), ("靜", "喧"), ("喧", "寂"), ("靜", "躁"), ("語", "默"),
    ("言", "默"), ("行", "藏"), ("顯", "晦"), ("顯", "微"), ("隱", "顯"),
    ("藏", "露"), ("潛", "躍"), ("忙", "閒"), ("勞", "逸"), ("勤", "惰"),
    # Quality, social & quantity opposition
    ("剛", "柔"), ("強", "弱"), ("疾", "徐"), ("快", "慢"), ("緩", "急"),
    ("智", "愚"), ("賢", "愚"), ("巧", "拙"), ("勇", "怯"), ("忠", "奸"),
    ("誠", "偽"), ("真", "妄"), ("實", "空"), ("正", "邪"), ("公", "私"),
    ("寬", "嚴"), ("奢", "儉"), ("奢", "樸"), ("華", "實"), ("質", "文"),
    ("雅", "俗"), ("聖", "凡"), ("仙", "凡"), ("主", "客"), ("賓", "主"),
    ("尊", "卑"), ("貴", "卑"), ("富", "貧"), ("飽", "飢"), ("飢", "飽"),
    ("甘", "苦"), ("甜", "苦"), ("香", "臭"), ("清", "濁"), ("潔", "污"),
    ("疏", "密"), ("精", "粗"), ("細", "粗"), ("專", "泛"), ("奇", "偶"),
    ("單", "雙"), ("獨", "眾"), ("孤", "群"), ("別", "逢"), ("遇", "違"),
    # 2-char classical antonym compounds
    ("冷暖", "炎涼"), ("興亡", "成敗"), ("悲歡", "離合"), ("陰晴", "圓缺"),
    ("榮辱", "得失"), ("古今", "中外"), ("生死", "存亡"), ("進退", "行藏"),
    ("虛實", "有無"), ("動靜", "語默"), ("盛衰", "榮枯"), ("窮通", "禍福"),
    ("來往", "去留"), ("開謝", "浮沉"), ("俯仰", "升降"), ("賞罰", "褒貶"),
)


def normalize_trad_variants(text: str) -> str:
    """Normalize variant forms to Canonical Traditional Chinese WITHOUT t2s simplification."""
    out = text.translate(_VARIANT_TRANS)
    return out


def _assert_no_t2s_corruption() -> None:
    """Guardrail ensuring variant map never collapses distinct Traditional chars."""
    for c1, c2 in FORBIDDEN_T2S_COLLAPSE_PAIRS:
        assert normalize_trad_variants(c1) != normalize_trad_variants(c2), (
            f"Forbidden t2s collapse detected between {c1} and {c2}"
        )


def _is_pure_hanzi(s: str) -> bool:
    return bool(s) and bool(_HANZI_RE.match(s))


def _fetch_url_json(url: str, timeout: int = 25, max_retries: int = 4) -> Any:
    import time as _time
    import urllib.error

    for attempt in range(max_retries):
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "CentoPoetryBot/1.0 (Academic Classical Poetry Research)"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and attempt + 1 < max_retries:
                retry_after = float(exc.headers.get("Retry-After", 2.0 * (2**attempt)))
                _time.sleep(min(retry_after, 15.0))
                continue
            raise
        except Exception:
            if attempt + 1 < max_retries:
                _time.sleep(1.5 * (2**attempt))
                continue
            raise
    raise RuntimeError(f"Failed to fetch URL after {max_retries} attempts: {url}")


def _load_shenglvqimeng(cache_dir: Path) -> dict[str, Any]:
    """Load `shenglvqimeng.json` from chinese-poetry external dir or GitHub fallback."""
    candidates = [
        EXTERNAL_DATA_DIR / "chinese-poetry" / "蒙学" / "shenglvqimeng.json",
        cache_dir / "shenglvqimeng.json",
    ]
    for p in candidates:
        if p.exists() and p.stat().st_size > 1000:
            return json.loads(p.read_text(encoding="utf-8"))

    cache_dir.mkdir(parents=True, exist_ok=True)
    url = (
        "https://raw.githubusercontent.com/chinese-poetry/chinese-poetry/"
        "master/%E8%92%99%E5%AD%A6/shenglvqimeng.json"
    )
    data = _fetch_url_json(url)
    (cache_dir / "shenglvqimeng.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return data


def _fetch_wikisource_book(book_title: str, cache_path: Path, shared_path: Path) -> dict[str, str]:
    """Load 30 rhyme subpages `{rhyme_key: wikitext}` for `笠翁對韻` or `訓蒙駢句`."""
    for p in (shared_path, cache_path):
        if p.exists() and p.stat().st_size > 5000:
            try:
                loaded = json.loads(p.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    if all(k in loaded for k in RHYME_30):
                        return {k: str(loaded[k]) for k in RHYME_30}
                    if all(f"{book_title}/{k}" in loaded for k in RHYME_30):
                        return {k: str(loaded[f"{book_title}/{k}"]) for k in RHYME_30}
            except Exception:
                pass

    # Batch query all 30 subpages in a single MediaWiki revisions request (avoids 429 rate limits)
    titles = "|".join(f"{book_title}/{r}" for r in RHYME_30)
    url = "https://zh.wikisource.org/w/api.php?" + urllib.parse.urlencode(
        {
            "action": "query",
            "prop": "revisions",
            "rvprop": "content",
            "rvslots": "main",
            "titles": titles,
            "format": "json",
        }
    )
    payload = _fetch_url_json(url, timeout=30)
    pages_obj = payload.get("query", {}).get("pages", {})
    pages: dict[str, str] = {}
    for page_data in pages_obj.values():
        title = str(page_data.get("title", ""))
        if "/" in title:
            rhyme = title.split("/", 1)[1]
            revs = page_data.get("revisions", [])
            if revs:
                slots = revs[0].get("slots", {})
                wt = slots.get("main", {}).get("*", "") or revs[0].get("*", "")
                if wt:
                    pages[rhyme] = wt

    missing = [r for r in RHYME_30 if r not in pages]
    if missing:
        raise RuntimeError(f"Missing Wikisource rhyme subpages for {book_title}: {missing}")

    ordered = {r: pages[r] for r in RHYME_30}
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    cache_path.write_text(json.dumps(ordered, ensure_ascii=False, indent=2), encoding="utf-8")
    return ordered


def clean_wikitext_to_paragraphs(wikitext: str) -> list[str]:
    """Strip MediaWiki headers, templates, links, and inline notes into clean Traditional lines."""
    text = re.sub(r"<!--.*?-->", "", wikitext, flags=re.DOTALL)
    text = re.sub(r"<ref[^>]*>.*?</ref>", "", text, flags=re.DOTALL)
    text = re.sub(r"<[^>]+>", "", text)
    # Iteratively strip nested {{...}} templates
    prev = None
    while prev != text:
        prev = text
        text = re.sub(r"\{\{[^{}]*\}\}", "", text)
    # Resolve [[target|label]] -> label and [[label]] -> label
    text = re.sub(r"\[\[(?:[^|\]]*\|)?([^\]]+)\]\]", r"\1", text)
    # Strip inline parenthetical annotations
    text = re.sub(r"（[^）]*）|\([^)]*\)|\[[^\]]*\]|【[^】]*】", "", text)

    lines: list[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip().lstrip(":*#").strip()
        line = line.replace("\u3000", "").replace(" ", "").replace("\t", "")
        if not line:
            continue
        if line.startswith("__") or "Category:" in line or "分類:" in line:
            continue
        # Normalize punctuation variants (including U+FE50 SMALL COMMA `﹐` found in 訓蒙駢句)
        line = (
            line.replace("﹐", "，")
            .replace(",", "，")
            .replace("、", "，")
            .replace(";", "；")
            .replace("!", "。")
            .replace("！", "。")
            .replace("?", "。")
            .replace("？", "。")
            .replace(".", "。")
        )
        line = normalize_trad_variants(line)
        if any("\u4e00" <= ch <= "\u9fff" for ch in line):
            lines.append(line)
    return lines


def _is_explicit_dui_clause(clause: str) -> tuple[str, str] | None:
    """Return `(left, right)` if `clause` is `X對Y` with `len(X) == len(Y) in {1, 2, 3}`."""
    n = len(clause)
    if n in (3, 5, 7):
        mid = n // 2
        if clause[mid] == "對":
            left, right = clause[:mid], clause[mid + 1 :]
            if _is_pure_hanzi(left) and _is_pure_hanzi(right) and left != right:
                return left, right
    return None


def parse_duiyun_paragraph(
    paragraph: str,
    source: str,
    rhyme: str,
    split: str = "train",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Parse a single paragraph/line of Duiyun prose into:
    - `gold_couplets`: 5-char and 7-char parallel couplets (`struct_score = 3`)
    - `sub_pairs`: 1/2/3/4-char parallel lexical pairs
    """
    para = normalize_trad_variants(paragraph.strip())
    para = (
        para.replace("﹐", "，")
        .replace(",", "，")
        .replace("、", "，")
        .replace(";", "；")
        .replace("！", "。")
        .replace("？", "。")
        .replace("\u3000", "")
        .replace(" ", "")
    )
    para = re.sub(r"（[^）]*）|\([^)]*\)", "", para)

    gold_couplets: list[dict[str, Any]] = []
    sub_pairs: list[dict[str, Any]] = []

    def _add_pair(u: str, v: str, pattern: str) -> None:
        if not (_is_pure_hanzi(u) and _is_pure_hanzi(v)) or len(u) != len(v) or u == v:
            return
        k = len(u)
        if k == 11:
            # Classical 11-char Duiyun fan couplets omitting internal 4/7 comma pause:
            # e.g. `豪富石崇邀客不空金谷盞，風流山簡駐軍常醉習家池` -> 4-char + 7-char gold couplet
            _add_pair(u[:4], v[:4], "fan_11_head4")
            _add_pair(u[4:], v[4:], "fan_11_tail7")
            return
        if k in (5, 7):
            gold_couplets.append(
                {
                    "up": u,
                    "down": v,
                    "length": k,
                    "source": source,
                    "rhyme": rhyme,
                    "pattern": pattern,
                    "struct_score": 3,
                    "split": split,
                }
            )
        elif k in (1, 2, 3, 4):
            sub_pairs.append(
                {
                    "up": u,
                    "down": v,
                    "length": k,
                    "source": source,
                    "rhyme": rhyme,
                    "pattern": pattern,
                    "split": split,
                }
            )

    raw_sentences = [s.strip() for s in para.split("。") if s.strip()]
    # Pre-merge period-separated parallel wings in Liweng / Xunmeng:
    # e.g. `竹戶半開，對牖不知人在否。柴門深閉，停車還有客來無。` or `金章璞綬。布襪芒鞋。`
    sentences: list[str] = []
    s_idx = 0
    while s_idx < len(raw_sentences):
        s_cur = raw_sentences[s_idx]
        if s_idx + 1 < len(raw_sentences) and "；" not in s_cur:
            s_nxt = raw_sentences[s_idx + 1]
            if "；" not in s_nxt:
                c1 = [c.strip() for c in s_cur.split("，") if c.strip()]
                c2 = [c.strip() for c in s_nxt.split("，") if c.strip()]
                # Two multi-clause wings with identical non-equal internal lengths like [4, 7] vs [4, 7]
                if (
                    len(c1) == len(c2) == 2
                    and len(c1[0]) != len(c1[1])
                    and len(c1[0]) == len(c2[0])
                    and len(c1[1]) == len(c2[1])
                ):
                    sentences.append(f"{s_cur}；{s_nxt}")
                    s_idx += 2
                    continue
                # Two single-clause equal-length non-`X對Y` sentences like `金章璞綬。布襪芒鞋。` or `11。11。`
                if (
                    len(c1) == len(c2) == 1
                    and len(c1[0]) == len(c2[0])
                    and len(c1[0]) in (3, 4, 5, 7, 11)
                    and _is_explicit_dui_clause(c1[0]) is None
                    and _is_explicit_dui_clause(c2[0]) is None
                ):
                    sentences.append(f"{c1[0]}，{c2[0]}")
                    s_idx += 2
                    continue
        sentences.append(s_cur)
        s_idx += 1

    for sent in sentences:
        # Case 1: Semicolon-separated multi-clause fan parallelism (e.g. 4+7 ; 4+7 or 4+6 ; 4+6)
        if "；" in sent:
            wings = [w.strip() for w in sent.split("；") if w.strip()]
            if len(wings) == 2:
                left_clauses = [c.strip() for c in wings[0].split("，") if c.strip()]
                right_clauses = [c.strip() for c in wings[1].split("，") if c.strip()]
                if len(left_clauses) == len(right_clauses):
                    for lc, rc in zip(left_clauses, right_clauses):
                        # Guard against `AB對CD ； EF對GH`
                        d1 = _is_explicit_dui_clause(lc)
                        d2 = _is_explicit_dui_clause(rc)
                        if d1 and d2:
                            _add_pair(d1[0], d1[1], "explicit_dui")
                            _add_pair(d2[0], d2[1], "explicit_dui")
                        elif len(lc) == len(rc):
                            _add_pair(lc, rc, "fan_parallel")
                    continue

        # Case 2: Comma-separated sequence within a period sentence
        clauses = [c.strip() for c in sent.split("，") if c.strip()]
        idx = 0
        while idx < len(clauses):
            cur = clauses[idx]
            cur_dui = _is_explicit_dui_clause(cur)

            if idx + 1 < len(clauses):
                nxt = clauses[idx + 1]
                nxt_dui = _is_explicit_dui_clause(nxt)

                # Both are explicit `X對Y` (e.g. `雲對雨，雪對風` or `山花對海樹，赤日對蒼穹`)
                if cur_dui is not None and nxt_dui is not None:
                    _add_pair(cur_dui[0], cur_dui[1], "explicit_dui")
                    idx += 1
                    continue

                # First is explicit `X對Y` and lengths differ (e.g. `晚照對晴空` alone or `雲對雨` before 5-char)
                if cur_dui is not None and len(cur) != len(nxt):
                    _add_pair(cur_dui[0], cur_dui[1], "explicit_dui")
                    idx += 1
                    continue

                # Adjacent equal-length parallel clauses (implicit 3/4-char or 5/7-char couplet!)
                # Note: even if ONE side of a genuine 5/7-char couplet happens to have `對` at mid
                # while the other side does NOT, `not (cur_dui and nxt_dui)` preserves the couplet!
                if len(cur) == len(nxt) and _is_pure_hanzi(cur) and _is_pure_hanzi(nxt):
                    # However, if `cur_dui` is 3-char (`A對B`) followed by a 3-char non-dui, check context:
                    if cur_dui is not None and len(cur) == 3:
                        _add_pair(cur_dui[0], cur_dui[1], "explicit_dui")
                        idx += 1
                        continue
                    pattern = "sentence_couplet" if len(cur) in (5, 7) else "implicit_parallel"
                    _add_pair(cur, nxt, pattern)
                    idx += 2
                    continue

            # Single / trailing explicit `X對Y` clause (e.g. `晚照對晴空。` or `嶺北對江東。`)
            if cur_dui is not None:
                _add_pair(cur_dui[0], cur_dui[1], "explicit_dui")
            idx += 1

    return gold_couplets, sub_pairs


def build_duiyun_tables(
    output_path: Path | None = None,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Parse all 3 Duiyun classics, enforce Xunmeng 50% blind holdout, and write JSON tables."""
    _assert_no_t2s_corruption()
    out_file = output_path or (DATASETS_DIR / "duiyun_tables.json")
    c_dir = cache_dir or (DATASETS_DIR / "_cache")
    c_dir.mkdir(parents=True, exist_ok=True)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    raw_train_couplets: list[dict[str, Any]] = []
    raw_train_subpairs: list[dict[str, Any]] = []
    xunmeng_holdout_pairs: list[dict[str, Any]] = []

    # 1. 《聲律啟蒙》 (100% train/dict)
    slqm = _load_shenglvqimeng(c_dir)
    for vol in slqm.get("content", []):
        for chap in vol.get("content", []):
            rhyme_name = normalize_trad_variants(str(chap.get("chapter", "")).replace(" ", ""))
            for para in chap.get("paragraphs", []):
                gc, sp = parse_duiyun_paragraph(para, "聲律啟蒙", rhyme_name, split="train")
                raw_train_couplets.extend(gc)
                raw_train_subpairs.extend(sp)

    # 2. 《笠翁對韻》 (30 rhyme subpages, 100% train/dict)
    liweng_pages = _fetch_wikisource_book(
        "笠翁對韻",
        cache_path=c_dir / "liweng_duiyun.json",
        shared_path=EXTERNAL_DATA_DIR / "profile_sources" / "liweng_duiyun.json",
    )
    for rhyme_key in RHYME_30:
        for line in clean_wikitext_to_paragraphs(liweng_pages[rhyme_key]):
            gc, sp = parse_duiyun_paragraph(line, "笠翁對韻", rhyme_key, split="train")
            raw_train_couplets.extend(gc)
            raw_train_subpairs.extend(sp)

    # 3. 《訓蒙駢句》 (30 rhyme subpages: even idx -> train, odd idx -> blind holdout!)
    xunmeng_pages = _fetch_wikisource_book(
        "訓蒙駢句",
        cache_path=c_dir / "xunmeng_pianju.json",
        shared_path=EXTERNAL_DATA_DIR / "profile_sources" / "xunmeng_pianju.json",
    )
    xunmeng_train_rhymes: list[str] = []
    xunmeng_holdout_rhymes: list[str] = []

    for r_idx, rhyme_key in enumerate(RHYME_30):
        is_holdout = (r_idx % 2) == 1
        split_name = "holdout" if is_holdout else "train"
        if is_holdout:
            xunmeng_holdout_rhymes.append(rhyme_key)
        else:
            xunmeng_train_rhymes.append(rhyme_key)

        for line in clean_wikitext_to_paragraphs(xunmeng_pages[rhyme_key]):
            gc, sp = parse_duiyun_paragraph(line, "訓蒙駢句", rhyme_key, split=split_name)
            if is_holdout:
                xunmeng_holdout_pairs.extend(gc)
                xunmeng_holdout_pairs.extend(sp)
            else:
                raw_train_couplets.extend(gc)
                raw_train_subpairs.extend(sp)

    # Deduplicate holdout pairs and build strict unordered holdout exclusion set
    # (including constituent 1-char and 2-char spans of holdout pairs for zero dict leakage!)
    dedup_holdout: list[dict[str, Any]] = []
    holdout_unordered: set[tuple[str, str]] = set()
    seen_holdout_ord: set[tuple[str, str]] = set()

    def _register_holdout_key(a: str, b: str) -> None:
        if a and b and a != b:
            holdout_unordered.add((a, b) if a <= b else (b, a))

    for item in xunmeng_holdout_pairs:
        u, v = item["up"], item["down"]
        _register_holdout_key(u, v)
        if len(u) == 4:
            _register_holdout_key(u[:2], v[:2])
            _register_holdout_key(u[2:], v[2:])
        elif len(u) == 5:
            _register_holdout_key(u[:2], v[:2])
        elif len(u) == 7:
            _register_holdout_key(u[:2], v[:2])
            _register_holdout_key(u[2:4], v[2:4])
        if (u, v) not in seen_holdout_ord:
            seen_holdout_ord.add((u, v))
            dedup_holdout.append(item)

    # Also derive high-confidence 2-char head phrases from 4-char & 5/7-char train Duiyun pairs
    derived_subpairs: list[dict[str, Any]] = []
    for item in raw_train_subpairs:
        if item["length"] == 4:
            u, v = item["up"], item["down"]
            derived_subpairs.append({**item, "up": u[:2], "down": v[:2], "length": 2, "pattern": "derived_4char_head2"})
            derived_subpairs.append({**item, "up": u[2:], "down": v[2:], "length": 2, "pattern": "derived_4char_tail2"})
    for item in raw_train_couplets:
        u, v = item["up"], item["down"]
        if item["length"] == 5:
            derived_subpairs.append(
                {
                    "up": u[:2], "down": v[:2], "length": 2,
                    "source": item["source"], "rhyme": item["rhyme"],
                    "pattern": "derived_5char_head2", "split": "train",
                }
            )
        elif item["length"] == 7:
            derived_subpairs.append(
                {
                    "up": u[:2], "down": v[:2], "length": 2,
                    "source": item["source"], "rhyme": item["rhyme"],
                    "pattern": "derived_7char_pos12", "split": "train",
                }
            )
            derived_subpairs.append(
                {
                    "up": u[2:4], "down": v[2:4], "length": 2,
                    "source": item["source"], "rhyme": item["rhyme"],
                    "pattern": "derived_7char_pos34", "split": "train",
                }
            )
    raw_train_subpairs.extend(derived_subpairs)

    # Filter & deduplicate gold_couplets (5/7-char, zero overlap with xunmeng_holdout)
    gold_couplets: list[dict[str, Any]] = []
    seen_couplets: set[tuple[str, str]] = set()
    for item in raw_train_couplets:
        u, v = item["up"], item["down"]
        u_key = (u, v) if u <= v else (v, u)
        if u_key in holdout_unordered or (u, v) in seen_couplets:
            continue
        seen_couplets.add((u, v))
        gold_couplets.append(item)

    # Build antonym lookup set first so we can separate same-class vs antonym pairs cleanly
    antonym_unordered: set[tuple[str, str]] = set()
    antonym_list: list[list[str]] = []
    for a, b in _CLASSICAL_ANTONYM_SEEDS:
        na, nb = normalize_trad_variants(a), normalize_trad_variants(b)
        if na == nb:
            continue
        uk = (na, nb) if na <= nb else (nb, na)
        if uk not in antonym_unordered:
            antonym_unordered.add(uk)
            antonym_list.append([na, nb])

    # Filter & deduplicate same_class_pairs (1/2/3/4-char, zero overlap with xunmeng_holdout)
    same_class_pairs: list[dict[str, Any]] = []
    seen_subpairs: set[tuple[str, str]] = set()
    attested_antonyms = 0
    for item in raw_train_subpairs:
        u, v = item["up"], item["down"]
        u_key = (u, v) if u <= v else (v, u)
        if u_key in antonym_unordered:
            attested_antonyms += 1
        if u_key in holdout_unordered or (u, v) in seen_subpairs:
            continue
        seen_subpairs.add((u, v))
        entry = dict(item)
        entry["is_antonym"] = u_key in antonym_unordered
        same_class_pairs.append(entry)

    # Hard assertion: ZERO unordered pair overlap between train/dict tables and blind holdout
    for item in gold_couplets:
        uk = (item["up"], item["down"]) if item["up"] <= item["down"] else (item["down"], item["up"])
        assert uk not in holdout_unordered, f"Holdout leakage in gold_couplets: {uk}"
    for item in same_class_pairs:
        uk = (item["up"], item["down"]) if item["up"] <= item["down"] else (item["down"], item["up"])
        assert uk not in holdout_unordered, f"Holdout leakage in same_class_pairs: {uk}"

    stats = {
        "gold_couplets_total": len(gold_couplets),
        "gold_couplets_5char": sum(1 for x in gold_couplets if x["length"] == 5),
        "gold_couplets_7char": sum(1 for x in gold_couplets if x["length"] == 7),
        "gold_by_source": {
            src: sum(1 for x in gold_couplets if x["source"] == src)
            for src in ("聲律啟蒙", "笠翁對韻", "訓蒙駢句")
        },
        "same_class_pairs_total": len(same_class_pairs),
        "same_class_by_length": {
            str(k): sum(1 for x in same_class_pairs if x["length"] == k)
            for k in (1, 2, 3, 4)
        },
        "antonym_pairs_total": len(antonym_list),
        "antonym_duiyun_attestations": attested_antonyms,
        "xunmeng_train_rhyme_count": len(xunmeng_train_rhymes),
        "xunmeng_holdout_rhyme_count": len(xunmeng_holdout_rhymes),
        "xunmeng_holdout_pairs_total": len(dedup_holdout),
        "holdout_leakage_count": 0,
    }

    result = {
        "metadata": {
            "split_rule": "RHYME_30 parity: even idx (0,2..28) = train/dict, odd idx (1,3..29) = blind holdout",
            "xunmeng_train_rhymes": xunmeng_train_rhymes,
            "xunmeng_holdout_rhymes": xunmeng_holdout_rhymes,
            "stats": stats,
        },
        "gold_couplets": gold_couplets,
        "same_class_pairs": same_class_pairs,
        "antonym_pairs": antonym_list,
        "xunmeng_holdout_pairs": dedup_holdout,
    }

    out_file.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result


if __name__ == "__main__":
    res = build_duiyun_tables()
    print(json.dumps(res["metadata"]["stats"], ensure_ascii=False, indent=2))
