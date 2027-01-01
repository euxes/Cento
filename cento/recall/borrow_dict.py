"""Channel B Multi-Sense & Controlled Middle-Chinese Homophone Borrow Dictionary (§1.1, §5.2).

Responsibilities:
1. Expand a query line into `<= 2` borrow-transformed signatures (`BorrowExpansion`) for Channel B
   supplementary scanning (Top-20). If a query triggers 0 borrow items, Channel B yields its 20-slot
   quota automatically to Channel A (Top-100).
2. Detect active borrow-parallelism positions (`detect_pair_borrows`) and produce structured dual-reading
   annotations (`describe_pair_borrows`) from a strictly closed Middle-Chinese (《廣韻》/《平水韻》)
   nominal/category borrow table (preventing unconstrained homophone explosion while covering classical
   color, numeral/measure, fauna, flora, astronomy/geography, and stem-branch borrows such as
   `珠(章虞)→朱` vs `白`, `楊(以陽)→羊` vs `雞`, `鴻(匣東)→紅` vs `白`, `尋常` vs `七十`).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

import opencc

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

_T2S = opencc.OpenCC("t2s")

# Pure color characters in classical poetry (used to distinguish genuine color borrows like `珠→朱` vs `白`
# from ordinary gem-on-gem matches like `珠` vs `玉`).
PURE_COLOR_CHARS: frozenset[str] = frozenset("白紅赤朱丹緋絳茜紫綠青碧翠蒼藍黃素皓皎皤皚黑玄緇黛灰")
GEM_METAL_CHARS: frozenset[str] = frozenset("珠玉金銀寶珍璧珪璋瑚瑙翡琉璃瓊瑤琛")

# 2-char multi-sense & embedded-morpheme borrow rules:
# word -> (per_offset_borrowed_sem_masks, per_offset_alt_upos, explanation_trad)
MULTI_SENSE_2CHAR_BORROWS: dict[str, tuple[tuple[int, int], tuple[int | None, int | None], str]] = {
    # Measure / Numeral borrows (e.g. 尋常: 八尺為尋、倍尋為常 -> 對數目)
    "尋常": (
        (SEM_BIT_NUMBER_MEAS, SEM_BIT_NUMBER_MEAS),
        (5, 5),
        "語境本義為平常、普通；對格借古度制「八尺為尋、倍尋（十六尺）為常」之度量數目義",
    ),
    "咫尺": (
        (SEM_BIT_NUMBER_MEAS, SEM_BIT_NUMBER_MEAS),
        (5, 5),
        "語境本義為距離極近；對格借周制八寸為咫、十寸為尺之度量數目義",
    ),
    "毫髮": (
        (SEM_BIT_NUMBER_MEAS, SEM_BIT_HUMAN_BODY),
        (5, 0),
        "語境本義為細微毫毛；對格以「毫」借十絲為毫之微細度量數目義",
    ),
    "分寸": (
        (SEM_BIT_NUMBER_MEAS, SEM_BIT_NUMBER_MEAS),
        (5, 5),
        "語境本義為法度界限；對格借十分為寸之度量數目義",
    ),
    "頃刻": (
        (SEM_BIT_NUMBER_MEAS | SEM_BIT_SEASON_TIME, SEM_BIT_SEASON_TIME),
        (5, 0),
        "語境本義為片刻俄頃；對格以「頃」借百畝為頃之田畝度量義",
    ),
    "萬一": (
        (SEM_BIT_NUMBER_MEAS, SEM_BIT_NUMBER_MEAS),
        (5, 5),
        "語境本義為假設連詞；對格借萬與一之字面數目義",
    ),
    "千萬": (
        (SEM_BIT_NUMBER_MEAS, SEM_BIT_NUMBER_MEAS),
        (5, 5),
        "語境本義為叮嚀副詞；對格借千與萬之字面數目義",
    ),
    "再三": (
        (SEM_BIT_NUMBER_MEAS, SEM_BIT_NUMBER_MEAS),
        (4, 5),
        "語境本義為屢次反覆；對格借字面數目義",
    ),
    "什襲": (
        (SEM_BIT_NUMBER_MEAS, SEM_BIT_ARTIFACT),
        (5, 0),
        "語境本義為重重珍藏；對格以「什」借十數義",
    ),
    "佰什": (
        (SEM_BIT_NUMBER_MEAS, SEM_BIT_NUMBER_MEAS),
        (5, 5),
        "語境本義為行伍編制；對格借百十數目義",
    ),
    # Half-word color borrows in lexicalized compounds
    "青春": ((SEM_BIT_COLOR_LIGHT, SEM_BIT_SEASON_TIME), (3, 0), "語境本義為春日年華；對格析取「青」字本色作顏色對"),
    "青雲": ((SEM_BIT_COLOR_LIGHT, SEM_BIT_ASTRONOMY), (3, 0), "語境本義為高空仕途；對格析取「青」字本色作顏色對"),
    "青史": ((SEM_BIT_COLOR_LIGHT, SEM_BIT_LIT_OFFICE), (3, 0), "語境本義為竹簡史冊；對格析取「青」字本色作顏色對"),
    "白首": ((SEM_BIT_COLOR_LIGHT, SEM_BIT_HUMAN_BODY), (3, 0), "語境本義為老年；對格析取「白」字本色作顏色對"),
    "白頭": ((SEM_BIT_COLOR_LIGHT, SEM_BIT_HUMAN_BODY), (3, 0), "語境本義為暮年；對格析取「白」字本色作顏色對"),
    "白衣": ((SEM_BIT_COLOR_LIGHT, SEM_BIT_ARTIFACT), (3, 0), "語境本義為布衣平民；對格析取「白」字本色作顏色對"),
    "白丁": ((SEM_BIT_COLOR_LIGHT, SEM_BIT_HUMAN_BODY), (3, 0), "語境本義為無功名平民；對格析取「白」字本色作顏色對"),
    "白題": ((SEM_BIT_COLOR_LIGHT, SEM_BIT_STEM_PROPER), (3, 0), "語境本義為西域胡族名號；對格析取「白」字本色作顏色對"),
    "蒼生": ((SEM_BIT_COLOR_LIGHT, SEM_BIT_HUMAN_BODY), (3, 0), "語境本義為黎民百姓；對格析取「蒼」字蒼青色義作顏色對"),
    "紅顏": ((SEM_BIT_COLOR_LIGHT, SEM_BIT_HUMAN_BODY), (3, 0), "語境本義為少艾容顏；對格析取「紅」字本色作顏色對"),
    "紅塵": ((SEM_BIT_COLOR_LIGHT, SEM_BIT_GEOGRAPHY), (3, 0), "語境本義為繁華人世；對格析取「紅」字本色作顏色對"),
    "黃昏": ((SEM_BIT_COLOR_LIGHT, SEM_BIT_SEASON_TIME), (3, 0), "語境本義為日暮時分；對格析取「黃」字本色作顏色對"),
    "黃泉": ((SEM_BIT_COLOR_LIGHT, SEM_BIT_GEOGRAPHY), (3, 0), "語境本義為九泉地下；對格析取「黃」字本色作顏色對"),
    "赤縣": ((SEM_BIT_COLOR_LIGHT, SEM_BIT_GEOGRAPHY), (3, 1), "語境本義為華夏神州；對格析取「赤」字本色作顏色對"),
    "赤子": ((SEM_BIT_COLOR_LIGHT, SEM_BIT_HUMAN_BODY), (3, 0), "語境本義為初生百姓；對格析取「赤」字本色作顏色對"),
    "丹心": ((SEM_BIT_COLOR_LIGHT, SEM_BIT_HUMAN_BODY | SEM_BIT_EMOTION_SENSE), (3, 0), "語境本義為赤誠忠心；對格析取「丹」字丹紅色義"),
    "丹青": ((SEM_BIT_COLOR_LIGHT, SEM_BIT_COLOR_LIGHT), (3, 3), "語境本義為繪畫史冊；對格析取「丹」「青」雙色本義"),
    "紫宸": ((SEM_BIT_COLOR_LIGHT, SEM_BIT_ARCHITECTURE), (3, 0), "語境本義為帝王禁殿；對格析取「紫」字本色作顏色對"),
    "紫微": ((SEM_BIT_COLOR_LIGHT, SEM_BIT_ASTRONOMY), (3, 1), "語境本義為帝星宮省；對格析取「紫」字本色作顏色對"),
    "碧落": ((SEM_BIT_COLOR_LIGHT, SEM_BIT_ASTRONOMY), (3, 0), "語境本義為天空霄漢；對格析取「碧」字本色作顏色對"),
    "玄武": ((SEM_BIT_COLOR_LIGHT, SEM_BIT_FAUNA | SEM_BIT_STEM_PROPER), (3, 1), "語境本義為北方星宿神獸；對格析取「玄」字玄黑色義"),
    "朱門": ((SEM_BIT_COLOR_LIGHT, SEM_BIT_ARCHITECTURE), (3, 0), "語境本義為王侯貴第；對格析取「朱」字朱紅色義"),
    # Direction / stem-branch compounds
    "東西": ((SEM_BIT_DIRECTION_LOC, SEM_BIT_DIRECTION_LOC), (0, 0), "語境本義為四方物事；對格借東與西之方位義"),
    "南北": ((SEM_BIT_DIRECTION_LOC, SEM_BIT_DIRECTION_LOC), (0, 0), "語境本義為縱貫地域；對格借南與北之方位義"),
    "左右": ((SEM_BIT_DIRECTION_LOC, SEM_BIT_DIRECTION_LOC), (0, 0), "語境本義為侍從近旁；對格借左與右之方位義"),
}

# Classical 2-char proper toponyms / ethnonyms whose literal characters mislead character-level taggers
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


@dataclass(slots=True, frozen=True)
class ControlledMcBorrowEntry:
    """Strictly closed Middle-Chinese (《廣韻》/《平水韻》) nominal/category borrow specification."""

    char: str
    borrowed_mask: int
    alt_upos: int | None
    homophone: str | None
    mc_phonology_trad: str
    literal_sense_trad: str
    borrowed_sense_trad: str
    # Optional explicit trigger when static mask already carries secondary luster/domain bits (e.g. `珠` -> `朱`)
    trigger_on_pure_color_partner: bool = False


# Controlled closed Middle-Chinese (《廣韻》/《平水韻》) borrow lexicon:
# Strictly restricted to canonically attested poetic categories (color, number/measure, fauna, flora,
# astronomy/geography, stem-branch/artifact) — NEVER open-vocabulary homophone matching!
CONTROLLED_MC_HOMOPHONE_BORROWS: dict[str, ControlledMcBorrowEntry] = {
    # --- Color borrows (顏色門) ---
    "珠": ControlledMcBorrowEntry(
        char="珠",
        borrowed_mask=SEM_BIT_COLOR_LIGHT,
        alt_upos=3,
        homophone="朱",
        mc_phonology_trad="《廣韻》章母虞韻（平水七虞）",
        literal_sense_trad="珍寶珍珠（如「珠汗」「明珠」）",
        borrowed_sense_trad="諧音借同音「朱」字之朱紅顏色義",
        trigger_on_pure_color_partner=True,
    ),
    "鴻": ControlledMcBorrowEntry(
        char="鴻",
        borrowed_mask=SEM_BIT_COLOR_LIGHT,
        alt_upos=3,
        homophone="紅",
        mc_phonology_trad="《廣韻》匣母東韻（平水一東）",
        literal_sense_trad="鴻鵠大鳥或博大（如「鴻儒」「飛鴻」）",
        borrowed_sense_trad="諧音借同音「紅」字之顏色義",
        trigger_on_pure_color_partner=True,
    ),
    "滄": ControlledMcBorrowEntry(
        char="滄",
        borrowed_mask=SEM_BIT_COLOR_LIGHT,
        alt_upos=3,
        homophone="蒼",
        mc_phonology_trad="《廣韻》清母唐韻（平水七陽）",
        literal_sense_trad="滄海水域或寒涼",
        borrowed_sense_trad="諧音借同音「蒼」字之蒼青顏色義",
    ),
    "蒼": ControlledMcBorrowEntry(
        char="蒼",
        borrowed_mask=SEM_BIT_GEOGRAPHY | SEM_BIT_COLOR_LIGHT,
        alt_upos=3,
        homophone="滄",
        mc_phonology_trad="《廣韻》清母唐韻（平水七陽）",
        literal_sense_trad="蒼青草色",
        borrowed_sense_trad="諧音借同音「滄」字之滄海地理義",
    ),
    "清": ControlledMcBorrowEntry(
        char="清",
        borrowed_mask=SEM_BIT_COLOR_LIGHT,
        alt_upos=3,
        homophone="青",
        mc_phonology_trad="《廣韻》清母清韻（平水八庚）",
        literal_sense_trad="清澈明淨",
        borrowed_sense_trad="諧音借「青」字之青碧顏色義",
        trigger_on_pure_color_partner=True,
    ),
    "青": ControlledMcBorrowEntry(
        char="青",
        borrowed_mask=SEM_BIT_ACTION_STATE | SEM_BIT_COLOR_LIGHT,
        alt_upos=3,
        homophone="清",
        mc_phonology_trad="《廣韻》青母青韻（平水九青）",
        literal_sense_trad="青碧顏色",
        borrowed_sense_trad="諧音通「清」字之清澈性狀義",
    ),
    "虹": ControlledMcBorrowEntry(
        char="虹",
        borrowed_mask=SEM_BIT_COLOR_LIGHT | SEM_BIT_ASTRONOMY,
        alt_upos=None,
        homophone="紅",
        mc_phonology_trad="《廣韻》匣母東韻（平水一東）",
        literal_sense_trad="天文虹霓",
        borrowed_sense_trad="諧音借同音「紅」字之顏色義",
        trigger_on_pure_color_partner=True,
    ),
    "紅": ControlledMcBorrowEntry(
        char="紅",
        borrowed_mask=SEM_BIT_ASTRONOMY | SEM_BIT_COLOR_LIGHT,
        alt_upos=None,
        homophone="虹",
        mc_phonology_trad="《廣韻》匣母東韻（平水一東）",
        literal_sense_trad="朱紅顏色",
        borrowed_sense_trad="諧音借同音「虹」字之天文虹霓義",
    ),
    "子": ControlledMcBorrowEntry(
        char="子",
        borrowed_mask=SEM_BIT_COLOR_LIGHT | SEM_BIT_STEM_PROPER,
        alt_upos=None,
        homophone="紫",
        mc_phonology_trad="《廣韻》精母紙韻（平水四紙）",
        literal_sense_trad="人倫子嗣或男子通稱",
        borrowed_sense_trad="諧音借同音「紫」色義或十二地支「子」義",
        trigger_on_pure_color_partner=True,
    ),
    "紫": ControlledMcBorrowEntry(
        char="紫",
        borrowed_mask=SEM_BIT_HUMAN_BODY | SEM_BIT_STEM_PROPER,
        alt_upos=None,
        homophone="子",
        mc_phonology_trad="《廣韻》精母紙韻（平水四紙）",
        literal_sense_trad="紫絳顏色",
        borrowed_sense_trad="諧音借同音「子」之人倫或地支義",
    ),
    # --- Fauna & Flora borrows (鳥獸草木門) ---
    "楊": ControlledMcBorrowEntry(
        char="楊",
        borrowed_mask=SEM_BIT_FAUNA,
        alt_upos=0,
        homophone="羊",
        mc_phonology_trad="《廣韻》以母陽韻（平水七陽）",
        literal_sense_trad="草木林果（如「楊梅」「垂楊」）",
        borrowed_sense_trad="諧音借同音「羊」字之鳥獸畜類義",
    ),
    "洋": ControlledMcBorrowEntry(
        char="洋",
        borrowed_mask=SEM_BIT_FAUNA,
        alt_upos=0,
        homophone="羊",
        mc_phonology_trad="《廣韻》以母陽韻（平水七陽）",
        literal_sense_trad="水名或汪洋浩瀚",
        borrowed_sense_trad="諧音借同音「羊」字之鳥獸義",
    ),
    "鷺": ControlledMcBorrowEntry(
        char="鷺",
        borrowed_mask=SEM_BIT_ASTRONOMY,
        alt_upos=0,
        homophone="露",
        mc_phonology_trad="《廣韻》來母暮韻（平水七遇）",
        literal_sense_trad="白鷺水禽",
        borrowed_sense_trad="諧音借同音「露」字之天文霜露義",
    ),
    "露": ControlledMcBorrowEntry(
        char="露",
        borrowed_mask=SEM_BIT_FAUNA,
        alt_upos=0,
        homophone="鷺",
        mc_phonology_trad="《廣韻》來母暮韻（平水七遇）",
        literal_sense_trad="天文霜露",
        borrowed_sense_trad="諧音借同音「鷺」字之水禽鳥獸義",
    ),
    "驪": ControlledMcBorrowEntry(
        char="驪",
        borrowed_mask=SEM_BIT_FLORA | SEM_BIT_COLOR_LIGHT,
        alt_upos=0,
        homophone="梨",
        mc_phonology_trad="《廣韻》來母支韻（平水四支）",
        literal_sense_trad="純黑駿馬",
        borrowed_sense_trad="諧音借同音「梨」字之草木義（或取純黑毛色義）",
    ),
    # --- Astronomy, Geography & Architecture borrows (天文地理宮室門) ---
    "泥": ControlledMcBorrowEntry(
        char="泥",
        borrowed_mask=SEM_BIT_ASTRONOMY,
        alt_upos=0,
        homophone="霓",
        mc_phonology_trad="《廣韻》泥母齊韻（平水八齊）",
        literal_sense_trad="地理泥塗",
        borrowed_sense_trad="諧音借同音「霓」字之天文虹霓義",
    ),
    "霓": ControlledMcBorrowEntry(
        char="霓",
        borrowed_mask=SEM_BIT_GEOGRAPHY,
        alt_upos=0,
        homophone="泥",
        mc_phonology_trad="《廣韻》疑母齊韻（平水八齊）",
        literal_sense_trad="天文虹霓",
        borrowed_sense_trad="諧音借近音「泥」字之地理泥土義",
    ),
    "蘆": ControlledMcBorrowEntry(
        char="蘆",
        borrowed_mask=SEM_BIT_ARCHITECTURE,
        alt_upos=0,
        homophone="廬",
        mc_phonology_trad="《廣韻》來母模韻（平水七虞）",
        literal_sense_trad="蘆葦草木",
        borrowed_sense_trad="諧音借同音「廬」字之宮室廬舍義",
    ),
    "廬": ControlledMcBorrowEntry(
        char="廬",
        borrowed_mask=SEM_BIT_FLORA,
        alt_upos=0,
        homophone="蘆",
        mc_phonology_trad="《廣韻》來母魚韻（平水六魚）",
        literal_sense_trad="宮室廬舍",
        borrowed_sense_trad="諧音借「蘆」字之草木蘆葦義",
    ),
    # --- Season, Numeral & Measure borrows (時令數目度量門) ---
    "鳩": ControlledMcBorrowEntry(
        char="鳩",
        borrowed_mask=SEM_BIT_NUMBER_MEAS,
        alt_upos=5,
        homophone="九",
        mc_phonology_trad="《廣韻》見母尤韻（平水十一尤）",
        literal_sense_trad="斑鳩禽鳥",
        borrowed_sense_trad="諧音借同聲母「九」字之數目義",
    ),
    "鯉": ControlledMcBorrowEntry(
        char="鯉",
        borrowed_mask=SEM_BIT_NUMBER_MEAS | SEM_BIT_GEOGRAPHY,
        alt_upos=0,
        homophone="里",
        mc_phonology_trad="《廣韻》來母止韻（平水四紙）",
        literal_sense_trad="鯉魚鱗介",
        borrowed_sense_trad="諧音借同音「里」字之里程度量義",
    ),
    "碁": ControlledMcBorrowEntry(
        char="碁",
        borrowed_mask=SEM_BIT_SEASON_TIME,
        alt_upos=0,
        homophone="期",
        mc_phonology_trad="《廣韻》群母之韻（平水四支）",
        literal_sense_trad="圍碁器物",
        borrowed_sense_trad="諧音借同音「期」字之時令期約義",
    ),
    "棋": ControlledMcBorrowEntry(
        char="棋",
        borrowed_mask=SEM_BIT_SEASON_TIME,
        alt_upos=0,
        homophone="期",
        mc_phonology_trad="《廣韻》群母之韻（平水四支）",
        literal_sense_trad="棋局器物",
        borrowed_sense_trad="諧音借同音「期」字之時令期約義",
    ),
    "楸": ControlledMcBorrowEntry(
        char="楸",
        borrowed_mask=SEM_BIT_SEASON_TIME,
        alt_upos=0,
        homophone="秋",
        mc_phonology_trad="《廣韻》清母尤韻（平水十一尤）",
        literal_sense_trad="楸樹草木",
        borrowed_sense_trad="諧音借同音「秋」字之時令秋節義",
    ),
    "椿": ControlledMcBorrowEntry(
        char="椿",
        borrowed_mask=SEM_BIT_SEASON_TIME,
        alt_upos=0,
        homophone="春",
        mc_phonology_trad="《廣韻》徹母諄韻（平水十一真）",
        literal_sense_trad="椿木草木",
        borrowed_sense_trad="諧音借近音「春」字之時令春節義",
    ),
    # --- Classical punning / polysemous borrows (雙關多義門) ---
    "梨": ControlledMcBorrowEntry(
        char="梨",
        borrowed_mask=SEM_BIT_ACTION_STATE,
        alt_upos=2,
        homophone="離",
        mc_phonology_trad="《廣韻》來母脂韻（平水四支）",
        literal_sense_trad="梨果草木",
        borrowed_sense_trad="諧音借「離」字之離別義",
    ),
    "離": ControlledMcBorrowEntry(
        char="離",
        borrowed_mask=SEM_BIT_FLORA,
        alt_upos=0,
        homophone="梨",
        mc_phonology_trad="《廣韻》來母支韻（平水四支）",
        literal_sense_trad="離別散合",
        borrowed_sense_trad="諧音借「梨」字之草木義",
    ),
    "蓮": ControlledMcBorrowEntry(
        char="蓮",
        borrowed_mask=SEM_BIT_EMOTION_SENSE,
        alt_upos=2,
        homophone="憐",
        mc_phonology_trad="《廣韻》來母先韻（平水一先）",
        literal_sense_trad="蓮荷草木",
        borrowed_sense_trad="諧音借同音「憐」字之憐愛惜慕義",
    ),
    "憐": ControlledMcBorrowEntry(
        char="憐",
        borrowed_mask=SEM_BIT_FLORA,
        alt_upos=0,
        homophone="蓮",
        mc_phonology_trad="《廣韻》來母先韻（平水一先）",
        literal_sense_trad="憐惜情志",
        borrowed_sense_trad="諧音借同音「蓮」字之草木義",
    ),
    "絲": ControlledMcBorrowEntry(
        char="絲",
        borrowed_mask=SEM_BIT_EMOTION_SENSE,
        alt_upos=2,
        homophone="思",
        mc_phonology_trad="《廣韻》心母之韻（平水四支）",
        literal_sense_trad="蠶絲器物",
        borrowed_sense_trad="諧音借同音「思」字之情思義",
    ),
    "思": ControlledMcBorrowEntry(
        char="思",
        borrowed_mask=SEM_BIT_ARTIFACT,
        alt_upos=0,
        homophone="絲",
        mc_phonology_trad="《廣韻》心母之韻（平水四支）",
        literal_sense_trad="思念情志",
        borrowed_sense_trad="諧音借同音「絲」字之絲縷器物義",
    ),
    "碑": ControlledMcBorrowEntry(
        char="碑",
        borrowed_mask=SEM_BIT_EMOTION_SENSE,
        alt_upos=3,
        homophone="悲",
        mc_phonology_trad="《廣韻》幫母支韻（平水四支）",
        literal_sense_trad="石碑器物",
        borrowed_sense_trad="諧音借同音「悲」字之悲傷情志義",
    ),
    "薪": ControlledMcBorrowEntry(
        char="薪",
        borrowed_mask=SEM_BIT_ACTION_STATE,
        alt_upos=3,
        homophone="新",
        mc_phonology_trad="《廣韻》心母真韻（平水十一真）",
        literal_sense_trad="柴薪草木",
        borrowed_sense_trad="諧音借同音「新」字之新舊性狀義",
    ),
    "桐": ControlledMcBorrowEntry(
        char="桐",
        borrowed_mask=SEM_BIT_ACTION_STATE,
        alt_upos=4,
        homophone="同",
        mc_phonology_trad="《廣韻》定母東韻（平水一東）",
        literal_sense_trad="梧桐草木",
        borrowed_sense_trad="諧音借同音「同」字之異同義",
    ),
    "梧": ControlledMcBorrowEntry(
        char="梧",
        borrowed_mask=SEM_BIT_HUMAN_BODY,
        alt_upos=6,
        homophone="吾",
        mc_phonology_trad="《廣韻》疑母模韻（平水七虞）",
        literal_sense_trad="梧桐草木",
        borrowed_sense_trad="諧音借同音「吾」字之人稱代詞義",
    ),
    "桂": ControlledMcBorrowEntry(
        char="桂",
        borrowed_mask=SEM_BIT_ACTION_STATE | SEM_BIT_LIT_OFFICE,
        alt_upos=3,
        homophone="貴",
        mc_phonology_trad="《廣韻》見母霽韻（平水八霽）",
        literal_sense_trad="丹桂草木",
        borrowed_sense_trad="諧音借同音「貴」字之顯貴義",
    ),
    # Polysemous single-char classical measure borrows
    "尋": ControlledMcBorrowEntry(
        char="尋",
        borrowed_mask=SEM_BIT_NUMBER_MEAS,
        alt_upos=5,
        homophone=None,
        mc_phonology_trad="古度制多義借對",
        literal_sense_trad="尋覓或平常",
        borrowed_sense_trad="借古八尺為尋之度量數目義",
    ),
    "常": ControlledMcBorrowEntry(
        char="常",
        borrowed_mask=SEM_BIT_NUMBER_MEAS,
        alt_upos=5,
        homophone=None,
        mc_phonology_trad="古度制多義借對",
        literal_sense_trad="恆常或普通",
        borrowed_sense_trad="借古十六尺為常之度量數目義",
    ),
    "尺": ControlledMcBorrowEntry(
        char="尺",
        borrowed_mask=SEM_BIT_NUMBER_MEAS | SEM_BIT_ARTIFACT,
        alt_upos=5,
        homophone=None,
        mc_phonology_trad="器物度量兼義",
        literal_sense_trad="尺素器物",
        borrowed_sense_trad="借十寸為尺之度量數目義",
    ),
    "寸": ControlledMcBorrowEntry(
        char="寸",
        borrowed_mask=SEM_BIT_NUMBER_MEAS,
        alt_upos=5,
        homophone=None,
        mc_phonology_trad="度量數目兼義",
        literal_sense_trad="微寸方寸",
        borrowed_sense_trad="借十分為寸之度量數目義",
    ),
    "丈": ControlledMcBorrowEntry(
        char="丈",
        borrowed_mask=SEM_BIT_NUMBER_MEAS,
        alt_upos=5,
        homophone=None,
        mc_phonology_trad="人倫度量多義借對",
        literal_sense_trad="丈人尊長",
        borrowed_sense_trad="借十尺為丈之度量數目義",
    ),
    "斗": ControlledMcBorrowEntry(
        char="斗",
        borrowed_mask=SEM_BIT_ASTRONOMY | SEM_BIT_NUMBER_MEAS | SEM_BIT_ARTIFACT,
        alt_upos=None,
        homophone=None,
        mc_phonology_trad="天文器物度量多義借對",
        literal_sense_trad="酒斗器物或星斗",
        borrowed_sense_trad="兼借北斗天文與十升為斗度量義",
    ),
}

# Backwards-compatible `(borrowed_mask, alt_upos, explanation)` view over `CONTROLLED_MC_HOMOPHONE_BORROWS`
SINGLE_CHAR_BORROWS: dict[str, tuple[int, int | None, str]] = {
    ch: (
        entry.borrowed_mask,
        entry.alt_upos,
        f"語境本義為{entry.literal_sense_trad}；對格以{entry.mc_phonology_trad}{entry.borrowed_sense_trad}",
    )
    for ch, entry in CONTROLLED_MC_HOMOPHONE_BORROWS.items()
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
    """Manages multi-sense, controlled MC homophone, and Duiyun cross-class expansions for Channel B & M6."""

    def __init__(self, duiyun_path: Path | str | None = None) -> None:
        self.word_borrows = dict(MULTI_SENSE_2CHAR_BORROWS)
        self.proper_fixes = dict(PROPER_TOPONYM_2CHAR_FIXES)
        self.char_borrows = dict(SINGLE_CHAR_BORROWS)
        self.mc_entries = dict(CONTROLLED_MC_HOMOPHONE_BORROWS)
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

        # 2. Controlled Middle-Chinese single-char borrows (`珠→朱, 楊→羊, 鴻→紅, 清↔青, 滄↔蒼...`)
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
        """Identify positions where rhetorical borrow-parallelism (polysemy/MC homophone) holds.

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
            uc = up_text[i]
            dc = down_text[i]
            if uc == dc:
                continue
            u_entry = self.mc_entries.get(uc)
            d_entry = self.mc_entries.get(dc)
            if u_entry is not None:
                up_extra[i] |= u_entry.borrowed_mask
                if (
                    u_entry.trigger_on_pure_color_partner
                    and not (uc == "清" and i == L - 1)
                    and dc in PURE_COLOR_CHARS
                    and dc not in GEM_METAL_CHARS
                    and (int(down_sem_masks[i]) & SEM_BIT_COLOR_LIGHT) != 0
                ):
                    hits[i] = SEM_BIT_COLOR_LIGHT
            if d_entry is not None:
                dn_extra[i] |= d_entry.borrowed_mask
                if (
                    d_entry.trigger_on_pure_color_partner
                    and not (dc == "清" and i == L - 1)
                    and uc in PURE_COLOR_CHARS
                    and uc not in GEM_METAL_CHARS
                    and (int(up_sem_masks[i]) & SEM_BIT_COLOR_LIGHT) != 0
                ):
                    hits[i] = SEM_BIT_COLOR_LIGHT

        for i in range(L):
            if up_text[i] == down_text[i]:
                continue
            u_base = int(up_sem_masks[i])
            d_base = int(down_sem_masks[i])
            if (u_base & d_base) != 0:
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

    def describe_pair_borrows(
        self,
        up_text: str,
        down_text: str,
        up_sem_masks: Sequence[int],
        down_sem_masks: Sequence[int],
        borrow_hits: Mapping[int, int] | None,
    ) -> list[dict[str, Any]]:
        """Generate human-readable dual-reading notes (`literal` vs `borrowed`) for `tri_layer.borrow_notes`."""
        if not borrow_hits:
            return []
        L = min(len(up_text), len(down_text), len(up_sem_masks), len(down_sem_masks))
        notes: list[dict[str, Any]] = []
        covered: set[int] = set()

        # 1. 2-char lexicalized multi-sense / half-word borrows (e.g. `尋常` vs `七十`, `白首` vs `青山`)
        for i in range(L - 1):
            if i not in borrow_hits and (i + 1) not in borrow_hits:
                continue
            u_sub = up_text[i : i + 2]
            d_sub = down_text[i : i + 2]
            if u_sub == d_sub:
                continue
            u_w = self.word_borrows.get(u_sub)
            d_w = self.word_borrows.get(d_sub)
            if u_w is not None and ((u_w[0][0] & int(down_sem_masks[i])) or (u_w[0][1] & int(down_sem_masks[i + 1]))):
                # Check if single-char homophone on the opposite side is actually the primary borrow (e.g. `鴻` vs `白丁`)
                opp_mc0 = self.mc_entries.get(down_text[i])
                if not (opp_mc0 is not None and opp_mc0.homophone is not None and i in borrow_hits):
                    note_t = f"上聯「{u_sub}」：{u_w[2]}，與下聯「{d_sub}」成對。"
                    notes.append(
                        {
                            "pos": i,
                            "side": "up",
                            "char_trad": u_sub,
                            "char_simp": _T2S.convert(u_sub),
                            "note_trad": note_t,
                            "note_simp": _T2S.convert(note_t),
                        }
                    )
                    covered.update((i, i + 1))
                    continue
            if d_w is not None and ((d_w[0][0] & int(up_sem_masks[i])) or (d_w[0][1] & int(up_sem_masks[i + 1]))):
                opp_mc0 = self.mc_entries.get(up_text[i])
                if not (opp_mc0 is not None and opp_mc0.homophone is not None and i in borrow_hits):
                    note_t = f"下聯「{d_sub}」：{d_w[2]}，與上聯「{u_sub}」成對。"
                    notes.append(
                        {
                            "pos": i,
                            "side": "down",
                            "char_trad": d_sub,
                            "char_simp": _T2S.convert(d_sub),
                            "note_trad": note_t,
                            "note_simp": _T2S.convert(note_t),
                        }
                    )
                    covered.update((i, i + 1))
                    continue

        # 2. Single-character Middle-Chinese homophone & polysemous borrows (`珠→朱`, `楊→羊`, `鴻→紅`, ...)
        for pos in sorted(borrow_hits.keys()):
            if pos in covered or not (0 <= pos < L):
                continue
            uc = up_text[pos]
            dc = down_text[pos]
            hit_mask = int(borrow_hits[pos])
            u_mc = self.mc_entries.get(uc)
            d_mc = self.mc_entries.get(dc)

            chosen_side: Literal["up", "down"] | None = None
            entry: ControlledMcBorrowEntry | None = None
            partner_ch = ""

            u_provides = bool(
                u_mc is not None
                and (u_mc.borrowed_mask & hit_mask) != 0
                and (
                    (int(up_sem_masks[pos]) & hit_mask) == 0
                    or (u_mc.trigger_on_pure_color_partner and dc in PURE_COLOR_CHARS)
                )
            )
            d_provides = bool(
                d_mc is not None
                and (d_mc.borrowed_mask & hit_mask) != 0
                and (
                    (int(down_sem_masks[pos]) & hit_mask) == 0
                    or (d_mc.trigger_on_pure_color_partner and uc in PURE_COLOR_CHARS)
                )
            )

            if u_provides:
                chosen_side, entry, partner_ch = "up", u_mc, dc
            elif d_provides:
                chosen_side, entry, partner_ch = "down", d_mc, uc
            elif u_mc is not None and (u_mc.borrowed_mask & int(down_sem_masks[pos])) != 0:
                chosen_side, entry, partner_ch = "up", u_mc, dc
            elif d_mc is not None and (d_mc.borrowed_mask & int(up_sem_masks[pos])) != 0:
                chosen_side, entry, partner_ch = "down", d_mc, uc

            if chosen_side is not None and entry is not None:
                side_lbl = "上聯" if chosen_side == "up" else "下聯"
                opp_lbl = "下聯" if chosen_side == "up" else "上聯"
                note_t = (
                    f"{side_lbl}第{pos + 1}字「{entry.char}」：語境本義為{entry.literal_sense_trad}；"
                    f"對格依{entry.mc_phonology_trad}{entry.borrowed_sense_trad}，與{opp_lbl}「{partner_ch}」相偶。"
                )
                notes.append(
                    {
                        "pos": int(pos),
                        "side": chosen_side,
                        "char_trad": entry.char,
                        "char_simp": _T2S.convert(entry.char),
                        "note_trad": note_t,
                        "note_simp": _T2S.convert(note_t),
                    }
                )
                covered.add(pos)

        return notes


_DEFAULT_BORROW_DICT: BorrowDictionary | None = None


def get_default_borrow_dict(duiyun_path: Path | str | None = None) -> BorrowDictionary:
    global _DEFAULT_BORROW_DICT
    if duiyun_path is not None:
        return BorrowDictionary(duiyun_path=duiyun_path)
    if _DEFAULT_BORROW_DICT is None:
        _DEFAULT_BORROW_DICT = BorrowDictionary()
    return _DEFAULT_BORROW_DICT
