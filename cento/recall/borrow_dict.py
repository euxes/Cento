"""Channel B Multi-Sense & Homophone Borrow Dictionary + Duiyun Cross-Class Seeds (§1.1, §5.2).

Responsibilities:
1. Expand a query line into `<= 2` borrow-transformed signatures (`BorrowExpansion`) for Channel B
   supplementary scanning (Top-20). If a query triggers 0 borrow items, Channel B yields its 20-slot
   quota automatically to Channel A (Top-100).
2. Detect active borrow-parallelism positions (`detect_pair_borrows`) between an upper and lower line
   so M6 `CoupletScorer` awards `借对` style tags and avoids false-positive `偏枯` penalties (e.g.
   `酒債尋常行處有 / 人生七十古來稀`: `尋常` borrows ancient 8-chi/16-chi measure mask `SEM_BIT_NUMBER_MEAS`
   to pair cleanly with `七十`).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

from cento.constants import (
    DATASETS_DIR,
    SEM_BIT_ACTION_STATE,
    SEM_BIT_ARCHITECTURE,
    SEM_BIT_ARTIFACT,
    SEM_BIT_ASTRONOMY,
    SEM_BIT_COLOR_LIGHT,
    SEM_BIT_DIRECTION_LOC,
    SEM_BIT_EMOTION_SENSE,
    SEM_BIT_FAUNA,
    SEM_BIT_FLORA,
    SEM_BIT_FOOD_GEM,
    SEM_BIT_GEOGRAPHY,
    SEM_BIT_HUMAN_BODY,
    SEM_BIT_LIT_OFFICE,
    SEM_BIT_NUMBER_MEAS,
    SEM_BIT_SEASON_TIME,
    SEM_BIT_STEM_PROPER,
)

# 2-char multi-sense & embedded-morpheme borrow rules:
# word -> (per_offset_borrowed_sem_masks, per_offset_alt_upos, explanation)
MULTI_SENSE_2CHAR_BORROWS: dict[str, tuple[tuple[int, int], tuple[int | None, int | None], str]] = {
    # Measure / Numeral borrows (e.g. 尋常: 八尺為尋、倍尋為常 -> 對數目)
    "尋常": ((SEM_BIT_NUMBER_MEAS, SEM_BIT_NUMBER_MEAS), (5, 5), "「尋常」借古八尺為尋、十六尺為常之度量數目義"),
    "咫尺": ((SEM_BIT_NUMBER_MEAS, SEM_BIT_NUMBER_MEAS), (5, 5), "「咫尺」借周制八寸十寸度量數目義"),
    "毫髮": ((SEM_BIT_NUMBER_MEAS, SEM_BIT_HUMAN_BODY), (5, 0), "「毫髮」借微細度量數目義"),
    "分寸": ((SEM_BIT_NUMBER_MEAS, SEM_BIT_NUMBER_MEAS), (5, 5), "「分寸」借度量數目義"),
    "頃刻": ((SEM_BIT_NUMBER_MEAS | SEM_BIT_SEASON_TIME, SEM_BIT_SEASON_TIME), (5, 0), "「頃刻」借百畝為頃之度量義"),
    "萬一": ((SEM_BIT_NUMBER_MEAS, SEM_BIT_NUMBER_MEAS), (5, 5), "「萬一」借數目義"),
    "千萬": ((SEM_BIT_NUMBER_MEAS, SEM_BIT_NUMBER_MEAS), (5, 5), "「千萬」借數目義"),
    "再三": ((SEM_BIT_NUMBER_MEAS, SEM_BIT_NUMBER_MEAS), (4, 5), "「再三」借數目義"),
    "什襲": ((SEM_BIT_NUMBER_MEAS, SEM_BIT_ARTIFACT), (5, 0), "「什襲」之什借十數義"),
    "佰什": ((SEM_BIT_NUMBER_MEAS, SEM_BIT_NUMBER_MEAS), (5, 5), "「佰什」借百十數目義"),
    # Half-word color borrows in lexicalized compounds
    "青春": ((SEM_BIT_COLOR_LIGHT, SEM_BIT_SEASON_TIME), (3, 0), "「青春」之青借青色義"),
    "青雲": ((SEM_BIT_COLOR_LIGHT, SEM_BIT_ASTRONOMY), (3, 0), "「青雲」之青借顏色義"),
    "青史": ((SEM_BIT_COLOR_LIGHT, SEM_BIT_LIT_OFFICE), (3, 0), "「青史」之青借顏色義"),
    "白首": ((SEM_BIT_COLOR_LIGHT, SEM_BIT_HUMAN_BODY), (3, 0), "「白首」之白借白色義"),
    "白頭": ((SEM_BIT_COLOR_LIGHT, SEM_BIT_HUMAN_BODY), (3, 0), "「白頭」之白借白色義"),
    "白衣": ((SEM_BIT_COLOR_LIGHT, SEM_BIT_ARTIFACT), (3, 0), "「白衣」之白借白色義"),
    "蒼生": ((SEM_BIT_COLOR_LIGHT, SEM_BIT_HUMAN_BODY), (3, 0), "「蒼生」之蒼借蒼青色義"),
    "紅顏": ((SEM_BIT_COLOR_LIGHT, SEM_BIT_HUMAN_BODY), (3, 0), "「紅顏」之紅借紅色義"),
    "紅塵": ((SEM_BIT_COLOR_LIGHT, SEM_BIT_GEOGRAPHY), (3, 0), "「紅塵」之紅借紅色義"),
    "黃昏": ((SEM_BIT_COLOR_LIGHT, SEM_BIT_SEASON_TIME), (3, 0), "「黃昏」之黃借黃色義"),
    "黃泉": ((SEM_BIT_COLOR_LIGHT, SEM_BIT_GEOGRAPHY), (3, 0), "「黃泉」之黃借黃色義"),
    "赤縣": ((SEM_BIT_COLOR_LIGHT, SEM_BIT_GEOGRAPHY), (3, 1), "「赤縣」之赤借赤色義"),
    "赤子": ((SEM_BIT_COLOR_LIGHT, SEM_BIT_HUMAN_BODY), (3, 0), "「赤子」之赤借赤色義"),
    "丹心": ((SEM_BIT_COLOR_LIGHT, SEM_BIT_HUMAN_BODY | SEM_BIT_EMOTION_SENSE), (3, 0), "「丹心」之丹借丹紅色義"),
    "丹青": ((SEM_BIT_COLOR_LIGHT, SEM_BIT_COLOR_LIGHT), (3, 3), "「丹青」借丹青雙色義"),
    "紫宸": ((SEM_BIT_COLOR_LIGHT, SEM_BIT_ARCHITECTURE), (3, 0), "「紫宸」之紫借紫色義"),
    "紫微": ((SEM_BIT_COLOR_LIGHT, SEM_BIT_ASTRONOMY), (3, 1), "「紫微」之紫借紫色義"),
    "碧落": ((SEM_BIT_COLOR_LIGHT, SEM_BIT_ASTRONOMY), (3, 0), "「碧落」之碧借碧色義"),
    "玄武": ((SEM_BIT_COLOR_LIGHT, SEM_BIT_FAUNA | SEM_BIT_STEM_PROPER), (3, 1), "「玄武」之玄借玄黑色義"),
    "朱門": ((SEM_BIT_COLOR_LIGHT, SEM_BIT_ARCHITECTURE), (3, 0), "「朱門」之朱借朱紅色義"),
    # Direction / stem-branch compounds
    "東西": ((SEM_BIT_DIRECTION_LOC, SEM_BIT_DIRECTION_LOC), (0, 0), "「東西」借方位義"),
    "南北": ((SEM_BIT_DIRECTION_LOC, SEM_BIT_DIRECTION_LOC), (0, 0), "「南北」借方位義"),
    "左右": ((SEM_BIT_DIRECTION_LOC, SEM_BIT_DIRECTION_LOC), (0, 0), "「左右」借方位義"),
}

# Classical 2-char proper toponyms / ethnonyms whose literal characters mislead character-level taggers
# (e.g. `月支` tagged as moon+branch NOUN instead of Western-Regions geography PROPN against `灞陵`)
PROPER_TOPONYM_2CHAR_FIXES: dict[str, tuple[tuple[int, int], tuple[int, int]]] = {
    name: ((SEM_BIT_GEOGRAPHY | SEM_BIT_STEM_PROPER, SEM_BIT_GEOGRAPHY | SEM_BIT_STEM_PROPER), (1, 1))
    for name in (
        "月支", "月氏", "樓蘭", "輪臺", "輪台", "玉門", "陽關", "陰山", "天山", "瀚海",
        "大宛", "康居", "烏孫", "龜茲", "高昌", "交河", "涼州", "瓜州", "沙州", "幽州",
        "灞陵", "茂陵", "昭陵", "長安", "洛陽", "襄陽", "咸陽", "巫峽", "巴峽", "瀟湘",
        "洞庭", "姑蘇", "錢塘", "金陵", "建業", "赤壁", "蒼梧", "蓬萊", "方丈", "瀛洲",
        "扶桑", "崑崙", "昆侖", "峨眉", "終南", "太行", "王屋", "五陵", "三秦", "八川",
    )
}

# Classical homophone & polysemous single-character borrow families (§5.2):
# char -> (borrowed_sem_bitmask, optional_alt_upos, explanation)
SINGLE_CHAR_BORROWS: dict[str, tuple[int, int | None, str]] = {
    # Homophone borrows (`清↔青, 滄↔蒼, 紅↔虹, 子↔紫, 洋↔羊, 泥↔霓, 梨↔離, 蓮↔憐, 絲↔思...`)
    "清": (SEM_BIT_COLOR_LIGHT, 3, "「清」諧音借「青」色義"),
    "青": (SEM_BIT_ACTION_STATE | SEM_BIT_COLOR_LIGHT, 3, "「青」諧音通「清」"),
    "滄": (SEM_BIT_COLOR_LIGHT, 3, "「滄」諧音借「蒼」色義"),
    "蒼": (SEM_BIT_GEOGRAPHY | SEM_BIT_COLOR_LIGHT, 3, "「蒼」諧音通「滄」"),
    "紅": (SEM_BIT_ASTRONOMY | SEM_BIT_COLOR_LIGHT, None, "「紅」諧音借天文「虹」義"),
    "虹": (SEM_BIT_COLOR_LIGHT | SEM_BIT_ASTRONOMY, None, "「虹」諧音借「紅」色義"),
    "鴻": (SEM_BIT_COLOR_LIGHT | SEM_BIT_FAUNA, None, "「鴻」諧音借「紅」色義"),
    "子": (SEM_BIT_COLOR_LIGHT | SEM_BIT_STEM_PROPER, None, "「子」借「紫」色或地支義"),
    "紫": (SEM_BIT_HUMAN_BODY | SEM_BIT_STEM_PROPER, None, "「紫」諧音通「子」"),
    "洋": (SEM_BIT_FAUNA, 0, "「洋」諧音借「羊」獸類義"),
    "泥": (SEM_BIT_ASTRONOMY, 0, "「泥」諧音借天文「霓」義"),
    "霓": (SEM_BIT_GEOGRAPHY, 0, "「霓」諧音借地理「泥」義"),
    "梨": (SEM_BIT_ACTION_STATE, 2, "「梨」諧音借「離」別義"),
    "離": (SEM_BIT_FLORA, 0, "「離」諧音借「梨」木義"),
    "蓮": (SEM_BIT_EMOTION_SENSE, 2, "「蓮」諧音借「憐」情志義"),
    "憐": (SEM_BIT_FLORA, 0, "「憐」諧音借「蓮」草木義"),
    "絲": (SEM_BIT_EMOTION_SENSE, 2, "「絲」諧音借「思」情志義"),
    "思": (SEM_BIT_ARTIFACT, 0, "「思」諧音借「絲」器物義"),
    "碑": (SEM_BIT_EMOTION_SENSE, 3, "「碑」諧音借「悲」情志義"),
    "鷺": (SEM_BIT_ASTRONOMY, 0, "「鷺」諧音借天文白「露」義"),
    "露": (SEM_BIT_FAUNA, 0, "「露」諧音借「鷺」禽義"),
    "蘆": (SEM_BIT_ARCHITECTURE, 0, "「蘆」諧音借宮室「廬」義"),
    "廬": (SEM_BIT_FLORA, 0, "「廬」諧音借草木「蘆」義"),
    "薪": (SEM_BIT_ACTION_STATE, 3, "「薪」諧音借「新」義"),
    "桐": (SEM_BIT_ACTION_STATE, 4, "「桐」諧音借「同」義"),
    "碁": (SEM_BIT_SEASON_TIME, 0, "「碁」諧音借時令「期」義"),
    "棋": (SEM_BIT_SEASON_TIME, 0, "「棋」諧音借時令「期」義"),
    "鳩": (SEM_BIT_NUMBER_MEAS, 5, "「鳩」諧音借數目「九」義"),
    "鯉": (SEM_BIT_NUMBER_MEAS | SEM_BIT_GEOGRAPHY, 0, "「鯉」諧音借里程之「里」"),
    # Polysemous classical measure borrows
    "尋": (SEM_BIT_NUMBER_MEAS, 5, "「尋」借八尺度量義"),
    "常": (SEM_BIT_NUMBER_MEAS, 5, "「常」借十六尺度量義"),
    "尺": (SEM_BIT_NUMBER_MEAS | SEM_BIT_ARTIFACT, 5, "「尺」兼度量數目義"),
    "寸": (SEM_BIT_NUMBER_MEAS, 5, "「寸」兼度量數目義"),
    "丈": (SEM_BIT_NUMBER_MEAS, 5, "「丈」兼十尺度量義"),
    "斗": (SEM_BIT_ASTRONOMY | SEM_BIT_NUMBER_MEAS | SEM_BIT_ARTIFACT, None, "「斗」兼星斗、斗斛度量義"),
}


@dataclass(slots=True, frozen=True)
class BorrowExpansion:
    """A Channel B borrow-transformed query signature override on 1–2 character positions."""

    positions: tuple[int, ...]
    alt_sem_masks: dict[int, int]
    alt_upos: dict[int, int]
    reason: str
    priority: float = 1.0
    is_rhetorical_borrow: bool = True


class BorrowDictionary:
    """Manages multi-sense, homophone, and Duiyun cross-class pair expansions for Channel B & M6."""

    def __init__(self, duiyun_path: Path | str | None = None) -> None:
        self.word_borrows = dict(MULTI_SENSE_2CHAR_BORROWS)
        self.proper_fixes = dict(PROPER_TOPONYM_2CHAR_FIXES)
        self.char_borrows = dict(SINGLE_CHAR_BORROWS)
        self.duiyun_partners: dict[str, set[str]] = {}

        resolved = Path(duiyun_path) if duiyun_path else (DATASETS_DIR / "duiyun_tables.json")
        if resolved.is_file():
            self._load_duiyun_pairs(resolved)

    def _load_duiyun_pairs(self, path: Path) -> None:
        """Load non-holdout Duiyun lexical pairs from `duiyun_tables.json` (zero blind-test leakage)."""
        try:
            data = json.loads(path.read_text("utf-8"))
        except (OSError, json.JSONDecodeError):
            return
        for item in data.get("same_class_pairs", []):
            if not isinstance(item, Mapping):
                continue
            if item.get("split") == "holdout":
                continue
            u = str(item.get("up", "")).strip()
            d = str(item.get("down", "")).strip()
            if u and d and len(u) == len(d) and len(u) in (1, 2):
                self.duiyun_partners.setdefault(u, set()).add(d)
                self.duiyun_partners.setdefault(d, set()).add(u)

    def expand_query_borrows(
        self,
        norm_text: str,
        sem_masks: Sequence[int],
        coarse_upos: Sequence[int],
        max_expansions: int = 2,
    ) -> list[BorrowExpansion]:
        """Generate up to `max_expansions` (`<= 2`) borrow signatures for Channel B scanning.

        Only emits an expansion if its borrowed semantic bitmask adds at least one NEW semantic bit
        not already present in `sem_masks[pos]`! If empty, Channel B cedes its quota to Channel A.
        """
        L = len(norm_text)
        candidates: list[BorrowExpansion] = []
        covered_positions: set[int] = set()

        # 1. Higher-priority 2-char lexicalized borrows (e.g. `尋常`, `青春`, `白首`, `蒼生`)
        for i in range(L - 1):
            if i in covered_positions or (i + 1) in covered_positions:
                continue
            sub = norm_text[i : i + 2]
            rule = self.word_borrows.get(sub)
            if rule is None:
                continue
            (m0, m1), (u0, u1), reason = rule
            cur0 = int(sem_masks[i]) if i < len(sem_masks) else 0
            cur1 = int(sem_masks[i + 1]) if (i + 1) < len(sem_masks) else 0
            cu0 = int(coarse_upos[i]) if i < len(coarse_upos) else 0
            cu1 = int(coarse_upos[i + 1]) if (i + 1) < len(coarse_upos) else 0
            new_m0 = cur0 | m0
            new_m1 = cur1 | m1
            upos_changed = (u0 is not None and u0 != cu0) or (u1 is not None and u1 != cu1)
            if new_m0 == cur0 and new_m1 == cur1 and not upos_changed:
                continue
            alt_sem = {i: new_m0, i + 1: new_m1}
            alt_u: dict[int, int] = {
                i: u0 if u0 is not None else cu0,
                i + 1: u1 if u1 is not None else cu1,
            }
            candidates.append(
                BorrowExpansion(
                    positions=(i, i + 1),
                    alt_sem_masks=alt_sem,
                    alt_upos=alt_u,
                    reason=reason,
                    priority=2.0,
                    is_rhetorical_borrow=True,
                )
            )
            covered_positions.update((i, i + 1))

        # 2. Single-character homophone & polysemy borrows (`清↔青, 滄↔蒼, 紅↔虹, 子↔紫...`)
        for i, ch in enumerate(norm_text):
            if i in covered_positions:
                continue
            c_rule = self.char_borrows.get(ch)
            if c_rule is None:
                continue
            b_mask, b_upos, reason = c_rule
            cur = int(sem_masks[i]) if i < len(sem_masks) else 0
            added_bits = b_mask & (~cur)
            if added_bits == 0:
                continue
            alt_u_single: dict[int, int] = {}
            if b_upos is not None:
                alt_u_single[i] = b_upos
            elif i < len(coarse_upos):
                alt_u_single[i] = int(coarse_upos[i])
            # Prefer rhythm / content slots slightly when ranking >2 candidate borrows
            slot_boost = 0.2 if i in (1, 3, 5) else 0.0
            candidates.append(
                BorrowExpansion(
                    positions=(i,),
                    alt_sem_masks={i: cur | b_mask},
                    alt_upos=alt_u_single,
                    reason=reason,
                    priority=1.0 + slot_boost,
                )
            )

        candidates.sort(key=lambda x: x.priority, reverse=True)
        return candidates[:max_expansions]

    def enrich_proper_nouns(
        self,
        text: str,
        sem_masks: Sequence[int],
        coarse_upos: Sequence[int],
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Cleanly disambiguate 2-char classical proper toponyms (e.g. `月支` -> pure geography PROPN)."""
        L = len(text)
        sems = [int(x) for x in sem_masks[:L]]
        upos = [int(x) for x in coarse_upos[:L]]
        for i in range(L - 1):
            p_fix = self.proper_fixes.get(text[i : i + 2])
            if p_fix is not None:
                (m0, m1), (u0, u1) = p_fix
                sems[i] = m0
                sems[i + 1] = m1
                if upos[i] in (0, 1, 2):
                    upos[i] = u0
                if upos[i + 1] in (0, 1, 2):
                    upos[i + 1] = u1
        return tuple(sems), tuple(upos)

    def detect_pair_borrows(
        self,
        up_text: str,
        down_text: str,
        up_sem_masks: Sequence[int],
        down_sem_masks: Sequence[int],
        up_upos: Sequence[int] | None = None,
        down_upos: Sequence[int] | None = None,
    ) -> dict[int, int]:
        """Identify positions where rhetorical borrow-parallelism (polysemy/homophone) holds.

        Returns `{pos: matched_semantic_bitmask}`.
        """
        L = min(len(up_text), len(down_text), len(up_sem_masks), len(down_sem_masks))
        hits: dict[int, int] = {}

        up_extra = [0] * L
        dn_extra = [0] * L

        for i in range(L - 1):
            u_sub = up_text[i : i + 2]
            d_sub = down_text[i : i + 2]
            u_w = self.word_borrows.get(u_sub)
            d_w = self.word_borrows.get(d_sub)
            if u_w is not None:
                up_extra[i] |= u_w[0][0]
                up_extra[i + 1] |= u_w[0][1]
                # Lexicalized 2-char borrow (e.g. `尋常` paired with numeral `七十`): even if static mask
                # already pre-included NUMBER_MEAS, mark borrow when surface UPOS was non-numeral vs numeral!
                if u_sub != d_sub and d_w is None:
                    for off in (0, 1):
                        b_bit = u_w[0][off] & (SEM_BIT_NUMBER_MEAS | SEM_BIT_COLOR_LIGHT)
                        if b_bit and (int(down_sem_masks[i + off]) & b_bit):
                            if up_upos is None or down_upos is None or up_upos[i + off] != down_upos[i + off]:
                                hits[i + off] = b_bit
            if d_w is not None:
                dn_extra[i] |= d_w[0][0]
                dn_extra[i + 1] |= d_w[0][1]
                if u_sub != d_sub and u_w is None:
                    for off in (0, 1):
                        b_bit = d_w[0][off] & (SEM_BIT_NUMBER_MEAS | SEM_BIT_COLOR_LIGHT)
                        if b_bit and (int(up_sem_masks[i + off]) & b_bit):
                            if up_upos is None or down_upos is None or up_upos[i + off] != down_upos[i + off]:
                                hits[i + off] = b_bit

            # Duiyun attested cross-class 2-char巧對
            if d_sub in self.duiyun_partners.get(u_sub, ()):
                for k in (i, i + 1):
                    if (int(up_sem_masks[k]) & int(down_sem_masks[k])) == 0:
                        merged = int(up_sem_masks[k]) | int(down_sem_masks[k]) | SEM_BIT_ACTION_STATE
                        hits[k] = merged

        for i in range(L):
            u_c = self.char_borrows.get(up_text[i])
            if u_c is not None:
                up_extra[i] |= u_c[0]
            d_c = self.char_borrows.get(down_text[i])
            if d_c is not None:
                dn_extra[i] |= d_c[0]

        for i in range(L):
            u_base = int(up_sem_masks[i])
            d_base = int(down_sem_masks[i])
            if (u_base & d_base) != 0:
                # Exception: explicit lexicalized 2-char borrow like `尋常` vs `七十` where dynamic UPOS
                # didn't already carry NUMBER_MEAS, or even if one char overlapped on generic bit 15,
                # check if specific closed-class bit (NUMBER_MEAS / COLOR_LIGHT) matched ONLY via borrow!
                closed = SEM_BIT_NUMBER_MEAS | SEM_BIT_COLOR_LIGHT
                if ((u_base & d_base) & closed) == 0:
                    via_borrow = ((u_base | up_extra[i]) & (d_base | dn_extra[i])) & closed
                    if via_borrow != 0 and (up_extra[i] != 0 or dn_extra[i] != 0):
                        hits[i] = via_borrow
                continue
            inter = (u_base | up_extra[i]) & (d_base | dn_extra[i])
            if inter != 0:
                hits[i] = inter

        return hits


_DEFAULT_BORROW_DICT: BorrowDictionary | None = None


def get_default_borrow_dict(duiyun_path: Path | str | None = None) -> BorrowDictionary:
    global _DEFAULT_BORROW_DICT
    if duiyun_path is not None:
        return BorrowDictionary(duiyun_path=duiyun_path)
    if _DEFAULT_BORROW_DICT is None:
        _DEFAULT_BORROW_DICT = BorrowDictionary()
    return _DEFAULT_BORROW_DICT
