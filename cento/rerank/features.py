"""Explicit 18-dim alignment feature extractor & slot-locked character tokenizer (§5.3).

IRON RULE ON SLOT ORDER:
Model input is ALWAYS `[CLS] 上联(仄尾) [SEP] 下联(平尾) [SEP]` with `max_length = 18`.
Whenever `q_prof.inferred_role == "down"` (Ping-tail query seeking Ze-tail upper line),
`cand` MUST occupy slot 1 (up) and `q` MUST occupy slot 2 (down).

18-dim Explicit Alignment Feature Vector:
- Dims  0..6  (7): Per-position coarse UPOS compatibility (`UPOS_COMPAT_LUT[u_i, v_i]`, padded 0 for 5-char)
- Dims  7..13 (7): Per-position 16-bit classical semantic mask intersection (`(sem_u_i & sem_v_i) != 0`)
- Dim  14     (1): Rhythm pattern match (`rhythm_u == rhythm_v`)
- Dim  15     (1): Valid intra-line repetition topology match (`topo_u == topo_v != 0` AND repeated chars differ)
- Dim  16     (1): Negation polarity flip (`bool(neg_u) != bool(neg_v)`)
- Dim  17     (1): Channel C BERT-CCPoem sentence cosine similarity (`[-1, 1]`)
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np

from cento.constants import (
    CLASSICAL_NEG_CHARS,
    CONTENT_UPOS_IDS,
    CROSS_ENCODER_MAX_LENGTH,
    FUNCTION_UPOS_IDS,
    MAX_LINE_LEN,
    SEM_BIT_ACTION_STATE,
    SEM_BIT_ARCHITECTURE,
    SEM_BIT_ARTIFACT,
    SEM_BIT_ASTRONOMY,
    SEM_BIT_EMOTION_SENSE,
    SEM_BIT_FAUNA,
    SEM_BIT_FLORA,
    SEM_BIT_FOOD_GEM,
    SEM_BIT_GEOGRAPHY,
    SEM_BIT_HUMAN_BODY,
    SEM_BIT_LIT_OFFICE,
    SEM_BIT_SEASON_TIME,
)

EXPLICIT_FEAT_DIM: int = 18

_NON_ACTION_SEM_MASK: int = 0x7FFF
_MACRO_NATURE: int = (
    SEM_BIT_ASTRONOMY | SEM_BIT_GEOGRAPHY | SEM_BIT_SEASON_TIME | SEM_BIT_FLORA | SEM_BIT_FAUNA
)
_MACRO_MATERIAL: int = SEM_BIT_ARCHITECTURE | SEM_BIT_ARTIFACT | SEM_BIT_FOOD_GEM
_MACRO_HUMAN: int = SEM_BIT_HUMAN_BODY | SEM_BIT_LIT_OFFICE | SEM_BIT_EMOTION_SENSE

# Lexicalized 2-char internal antonym / cliché compounds that are NOT symmetric intra-line self-pairs
_LEXICAL_CLICHE_COMPOUNDS: frozenset[str] = frozenset(
    {
        "是非", "古今", "興亡", "得失", "死生", "生死", "榮辱", "悲歡", "離合",
        "淺深", "深淺", "遠近", "長短", "早晚", "有無", "多少", "高低", "寒暑",
        "盛衰", "浮沉", "升沉", "去留", "行藏", "進退", "成敗", "利害", "虛實",
    }
)

# Classical 2-char historical toponyms (`PROPN=1`, Geo+Proper mask `0x2002 = 8194`)
# ensuring compound toponyms like `月支` / `灞陵` receive exact 1.0 explicit alignment on both characters.
_CLASSICAL_2CHAR_TOPONYMS: frozenset[str] = frozenset(
    {
        "月支", "月氏", "灞陵", "霸陵", "茂陵", "昭陵", "杜陵", "渭城", "長安", "洛陽",
        "襄陽", "巫峽", "巴峽", "洞庭", "瀟湘", "崑崙", "祝融", "蓬萊", "蓬瀛", "武陵",
        "姑蘇", "匡廬", "峨眉", "陽關", "玉關", "樓蘭", "輪臺", "陰山", "天山", "祁連",
        "瀚海", "大漠", "玉門", "雁門", "金陵", "建業", "錢塘", "廣陵", "揚州", "益州",
        "錦城", "劍閣", "棧道", "函谷", "潼關", "孟津", "灞橋", "渭水", "涇水", "漢水",
    }
)


def _build_upos_compat_lut() -> np.ndarray:
    """Build 12x12 coarse UPOS compatibility lookup table in [0.0, 1.0]."""
    lut = np.zeros((12, 12), dtype=np.float32)
    for i in range(12):
        for j in range(12):
            if i == j:
                lut[i, j] = 1.0
            elif {i, j} == {0, 1}:  # NOUN <-> PROPN
                lut[i, j] = 0.80
            elif {i, j} == {2, 3}:  # VERB <-> ADJ (predicative)
                lut[i, j] = 0.70
            elif {i, j} in ({0, 5}, {1, 5}, {3, 4}, {2, 4}):
                lut[i, j] = 0.45
            elif i in CONTENT_UPOS_IDS and j in CONTENT_UPOS_IDS:
                lut[i, j] = 0.25
            elif i in FUNCTION_UPOS_IDS and j in FUNCTION_UPOS_IDS:
                lut[i, j] = 0.65
            else:
                lut[i, j] = 0.0
    return lut


UPOS_COMPAT_LUT: np.ndarray = _build_upos_compat_lut()


def _get_field(obj: Any, *names: str, default: Any = None) -> Any:
    if isinstance(obj, dict):
        for n in names:
            if n in obj and obj[n] is not None:
                return obj[n]
        return default
    for n in names:
        val = getattr(obj, n, None)
        if val is not None:
            return val
    return default


def extract_line_view(prof: Any) -> dict[str, Any]:
    """Normalize a `LineProfile`, `RecallCandidate`, or `dict` into canonical feature fields."""
    text = str(_get_field(prof, "norm_text", "text_trad", "text", default=""))
    length = int(_get_field(prof, "length", default=len(text)))
    role = _get_field(prof, "inferred_role", "role", default=None)

    upos_raw = _get_field(prof, "coarse_upos_7", "coarse_upos", default=())
    sem_raw = _get_field(prof, "sem_masks_7", "sem_masks", default=())
    tone_raw = _get_field(prof, "tone_bits_7", "tone_bits", default=())

    upos_7 = np.zeros(MAX_LINE_LEN, dtype=np.uint8)
    for idx in range(min(length, len(upos_raw), MAX_LINE_LEN)):
        upos_7[idx] = int(upos_raw[idx]) & 0x0F

    sem_7 = np.zeros(MAX_LINE_LEN, dtype=np.uint16)
    for idx in range(min(length, len(sem_raw), MAX_LINE_LEN)):
        sem_7[idx] = int(sem_raw[idx]) & 0xFFFF

    # Enrich 2-char classical historical toponyms (e.g. `月支` in `月支窟`, `灞陵` in `灞陵原`)
    if len(text) == length and length in (5, 7):
        for pos in range(length - 1):
            if text[pos : pos + 2] in _CLASSICAL_2CHAR_TOPONYMS:
                upos_7[pos] = 1
                upos_7[pos + 1] = 1
                sem_7[pos] |= 0x2002
                sem_7[pos + 1] |= 0x2002

    if role is None and len(tone_raw) >= length and length > 0:
        tail_tb = int(tone_raw[length - 1])
        role = "down" if tail_tb == 1 else "up"

    rhythm_id = int(_get_field(prof, "rhythm_id", default=0))
    intra_topo_id = int(_get_field(prof, "intra_topo_id", default=0))

    has_neg = _get_field(prof, "has_neg_polarity", "neg_flag", default=None)
    if has_neg is None:
        neg_flag = 1 if any(ch in CLASSICAL_NEG_CHARS for ch in text) else 0
    else:
        neg_flag = 1 if bool(has_neg) else 0

    sp_mask_raw = _get_field(prof, "self_pair_mask", default=None)
    if sp_mask_raw is not None:
        sp_mask = int(sp_mask_raw) & 0x0F
    else:
        sp_obj = _get_field(prof, "self_pair", default=None)
        if isinstance(sp_obj, dict) and sp_obj.get("active"):
            k_str = str(sp_obj.get("kind", "none"))
            k_b = 1 if k_str == "antonym" else (2 if k_str == "parallel" else 0)
            st_str = str(sp_obj.get("slot_type", ""))
            pos_s = {int(x) for x in (sp_obj.get("positions") or ())}
            s_b = 4 if (st_str == "head_0_2" or {0, 1, 2, 3}.issubset(pos_s)) else (8 if pos_s else 0)
            sp_mask = (k_b | s_b) & 0x0F
        else:
            sp_mask = 0

    return {
        "text": text,
        "length": length,
        "inferred_role": role or "up",
        "coarse_upos_7": upos_7,
        "sem_masks_7": sem_7,
        "rhythm_id": rhythm_id,
        "intra_topo_id": intra_topo_id,
        "neg_flag": neg_flag,
        "self_pair_mask": sp_mask,
    }


def compute_intra_topo_pattern(text: str) -> tuple[int, ...]:
    """Canonical first-occurrence equivalence pattern, e.g. `中巴之東巴東山` -> `(0,1,2,3,1,3,4)`."""
    seen: dict[str, int] = {}
    out: list[int] = []
    for ch in text:
        if ch not in seen:
            seen[ch] = len(seen)
        out.append(seen[ch])
    return tuple(out)


def is_valid_intra_topo_pair(
    up_text: str,
    down_text: str,
    up_topo_id: int | None = None,
    down_topo_id: int | None = None,
) -> bool:
    """§1.2 Rule 3: True iff both lines share a non-trivial intra-line repetition topology
    AND every repeated character position has `up_text[i] != down_text[i]`.
    """
    if len(up_text) != len(down_text) or not up_text:
        return False
    if up_topo_id is not None and down_topo_id is not None:
        if up_topo_id == 0 or down_topo_id == 0 or up_topo_id != down_topo_id:
            return False

    pat_u = compute_intra_topo_pattern(up_text)
    if len(set(pat_u)) == len(up_text):
        return False  # All characters distinct -> trivial topology
    pat_v = compute_intra_topo_pattern(down_text)
    if pat_u != pat_v:
        return False

    # Verify repeated slots do NOT use the exact same Hanzi across lines
    counts: dict[int, int] = {}
    for code in pat_u:
        counts[code] = counts.get(code, 0) + 1
    for idx, code in enumerate(pat_u):
        if counts[code] > 1 and up_text[idx] == down_text[idx]:
            return False
    return True


def order_query_candidate_slots(
    q_prof: Any,
    cand_profs: Sequence[Any],
) -> tuple[list[Any], list[Any], bool]:
    """Enforce `[CLS] up(Ze) [SEP] down(Ping) [SEP]` slot order!

    Returns `(up_items, down_items, swapped)` where `swapped=True` iff `q_prof.inferred_role == "down"`.
    """
    q_role = str(_get_field(q_prof, "inferred_role", "role", default="up"))
    if q_role == "down":
        # Ping-tail query is the LOWER line -> candidate MUST be placed in slot 1 (upper line)!
        up_items = list(cand_profs)
        down_items = [q_prof] * len(up_items)
        return up_items, down_items, True
    up_items = [q_prof] * len(cand_profs)
    down_items = list(cand_profs)
    return up_items, down_items, False


def build_explicit_features_batch(
    up_profs: Sequence[Any],
    down_profs: Sequence[Any],
    ccpoem_cos: Sequence[float] | np.ndarray | None = None,
) -> np.ndarray:
    """Build `[B, 18]` float32 explicit alignment matrix for slot-ordered `(up, down)` pairs."""
    n = len(up_profs)
    if n != len(down_profs):
        raise ValueError(f"Mismatched up/down batch sizes: {n} vs {len(down_profs)}")
    if n == 0:
        return np.zeros((0, EXPLICIT_FEAT_DIM), dtype=np.float32)

    up_views = [extract_line_view(p) for p in up_profs]
    down_views = [extract_line_view(p) for p in down_profs]

    up_upos = np.stack([v["coarse_upos_7"] for v in up_views], axis=0)      # [B, 7]
    down_upos = np.stack([v["coarse_upos_7"] for v in down_views], axis=0)  # [B, 7]
    up_sem = np.stack([v["sem_masks_7"] for v in up_views], axis=0)         # [B, 7]
    down_sem = np.stack([v["sem_masks_7"] for v in down_views], axis=0)     # [B, 7]
    lengths = np.array([v["length"] for v in up_views], dtype=np.int32)     # [B]

    pos_idx = np.arange(MAX_LINE_LEN, dtype=np.int32)[None, :]              # [1, 7]
    valid_pos = (pos_idx < lengths[:, None]).astype(np.float32)             # [B, 7]

    feats = np.zeros((n, EXPLICIT_FEAT_DIM), dtype=np.float32)
    # 0..6: Per-position UPOS compatibility
    feats[:, 0:7] = UPOS_COMPAT_LUT[up_upos, down_upos] * valid_pos
    # 7..13: Per-position 16-bit semantic mask intersection
    feats[:, 7:14] = ((up_sem & down_sem) != 0).astype(np.float32) * valid_pos

    from cento.profile.upos import CLASSICAL_LIANMIAN_UPOS

    # Construction-aware & nominal fine/macro-domain refinement (in-place over dims 0..13)
    for i in range(n):
        L = int(lengths[i])
        if L not in (5, 7):
            continue
        u_txt = up_views[i]["text"]
        d_txt = down_views[i]["text"]
        uu = up_upos[i]
        du = down_upos[i]
        us = up_sem[i]
        ds = down_sem[i]

        # 1) Pure nominal slots (`NOUN/PROPN` vs `NOUN/PROPN`): prevent generic `ACTION_STATE (0x8000)` bleed
        #    and distinguish fine-domain match (1.0) vs classical macro-domain Kuandui (0.45) vs orthogonal (0.0)
        for k in range(L):
            if uu[k] in (0, 1) and du[k] in (0, 1):
                su_nom = int(us[k]) & _NON_ACTION_SEM_MASK
                sd_nom = int(ds[k]) & _NON_ACTION_SEM_MASK
                if (su_nom & sd_nom) != 0:
                    feats[i, 7 + k] = 1.0
                elif (
                    ((su_nom & _MACRO_NATURE) and (sd_nom & _MACRO_NATURE))
                    or ((su_nom & _MACRO_MATERIAL) and (sd_nom & _MACRO_MATERIAL))
                    or ((su_nom & _MACRO_HUMAN) and (sd_nom & _MACRO_HUMAN))
                ):
                    feats[i, 7 + k] = 0.45
                else:
                    feats[i, 7 + k] = 0.0

        # 2) Disyllabic attributive modifier-noun heads at beats 0 and 2 (`浮世 [3,0]` <-> `暮年 [0,0]`)
        for b_pos in (0, 2):
            if b_pos + 1 < L and uu[b_pos + 1] in (0, 1) and du[b_pos + 1] in (0, 1):
                if uu[b_pos] in (0, 1, 3) and du[b_pos] in (0, 1, 3):
                    if feats[i, b_pos] < 0.90:
                        feats[i, b_pos] = 0.90

        # 3) Tail-3 attributive nominal (`ADJ+N+N`, e.g. `舊湖海/古少林/小樓臺`) vs `1+2` transitive lead verb (`困路岐/葬洛陽`)
        t3 = L - 3
        if uu[t3 + 1] in (0, 1) and uu[t3 + 2] in (0, 1) and du[t3 + 1] in (0, 1) and du[t3 + 2] in (0, 1):
            u_attr = uu[t3] in (0, 1, 3)
            d_attr = du[t3] in (0, 1, 3)
            u_lead = uu[t3] in (2, 7, 8)
            d_lead = du[t3] in (2, 7, 8)
            if u_attr and d_attr:
                if feats[i, t3] < 0.92:
                    feats[i, t3] = 0.92
            elif (uu[t3] == 3 and d_lead) or (du[t3] == 3 and u_lead):
                feats[i, t3] = 0.15
                feats[i, 7 + t3] = 1.0 if ((int(us[t3]) & int(ds[t3]) & _NON_ACTION_SEM_MASK) != 0) else 0.0

        # 4) Indivisible Lianmian head (`邂逅/徘徊`) vs decomposable `ADV/AUX + VERB` (`行看/已凝`)
        if len(u_txt) == L and len(d_txt) == L:
            u_lm0 = u_txt[:2] in CLASSICAL_LIANMIAN_UPOS
            d_lm0 = d_txt[:2] in CLASSICAL_LIANMIAN_UPOS
            if u_lm0 != d_lm0:
                other_u = du if u_lm0 else uu
                if other_u[0] in (4, 6, 7, 8) and other_u[1] == 2:
                    feats[i, 0] = min(feats[i, 0], 0.18)
                    feats[i, 7] = 1.0 if ((int(us[0]) & int(ds[0]) & _NON_ACTION_SEM_MASK) != 0) else 0.0

        # 5) Symmetric intra-line `self_pair` slot alignment vs asymmetric sentence-final cliché compound (`是非/古今`)
        u_sp = int(up_views[i]["self_pair_mask"])
        d_sp = int(down_views[i]["self_pair_mask"])
        if u_sp != 0 and d_sp != 0 and (u_sp & 0x0C) == (d_sp & 0x0C):
            for k in range(L):
                if feats[i, k] < 0.82:
                    feats[i, k] = 0.82
            sp_slots = (0, 1, 2, 3) if (u_sp & 0x04) else ((2, 3, 5, 6) if L == 7 else (0, 1, 3, 4))
            for k in sp_slots:
                if feats[i, 7 + k] < 0.85:
                    feats[i, 7 + k] = 0.85
        elif (u_sp & 0x08) != (d_sp & 0x08):
            non_sp_txt = d_txt if (u_sp & 0x08) else u_txt
            if len(non_sp_txt) == L and non_sp_txt[L - 2 : L] in _LEXICAL_CLICHE_COMPOUNDS:
                feats[i, L - 2] *= 0.45
                feats[i, L - 1] *= 0.45
                feats[i, 7 + L - 2] = 0.0
                feats[i, 7 + L - 1] = 0.0

    # 14: Rhythm match
    up_rhy = np.array([v["rhythm_id"] for v in up_views], dtype=np.int32)
    down_rhy = np.array([v["rhythm_id"] for v in down_views], dtype=np.int32)
    feats[:, 14] = (up_rhy == down_rhy).astype(np.float32)

    # 15: Valid intra-line repetition topology match
    for i in range(n):
        if is_valid_intra_topo_pair(
            up_views[i]["text"],
            down_views[i]["text"],
            up_views[i]["intra_topo_id"],
            down_views[i]["intra_topo_id"],
        ):
            feats[i, 15] = 1.0

    # 16: Negation polarity flip
    up_neg = np.array([v["neg_flag"] for v in up_views], dtype=np.int32)
    down_neg = np.array([v["neg_flag"] for v in down_views], dtype=np.int32)
    feats[:, 16] = (up_neg != down_neg).astype(np.float32)

    # 17: Channel C sentence cosine similarity
    if ccpoem_cos is not None:
        cos_arr = np.asarray(ccpoem_cos, dtype=np.float32)
        if cos_arr.shape != (n,):
            raise ValueError(f"ccpoem_cos shape {cos_arr.shape} != ({n},)")
        feats[:, 17] = np.clip(cos_arr, -1.0, 1.0)
    else:
        for i in range(n):
            c_val = _get_field(up_profs[i], "ccpoem_cos", default=None)
            if c_val is None:
                c_val = _get_field(down_profs[i], "ccpoem_cos", default=0.0)
            feats[i, 17] = float(np.clip(float(c_val), -1.0, 1.0))

    return feats


class Rbt3CharTokenizer:
    """Zero-overhead exact character-level BERT tokenizer matching `AutoTokenizer('hfl/rbt3')`.

    Produces fixed `[B, 18]` int64 arrays:
    `[CLS] up_char_1 .. up_char_L [SEP] down_char_1 .. down_char_L [SEP] [PAD]...`
    - 7-char couplets -> 17 active tokens + 1 PAD = 18
    - 5-char couplets -> 13 active tokens + 5 PAD = 18
    """

    def __init__(self, vocab_path_or_model: str | Path = "hfl/rbt3") -> None:
        self.max_length: int = CROSS_ENCODER_MAX_LENGTH
        p = Path(vocab_path_or_model)
        if p.is_file():
            # CRITICAL: use `.split("\n")`, NEVER `.splitlines()`, because `hfl/rbt3` vocab contains U+2028!
            vocab_lines = p.read_text(encoding="utf-8").rstrip("\n").split("\n")
            self.vocab: dict[str, int] = {tok: idx for idx, tok in enumerate(vocab_lines)}
        elif p.is_dir() and (p / "vocab.txt").is_file():
            vocab_lines = (p / "vocab.txt").read_text(encoding="utf-8").rstrip("\n").split("\n")
            self.vocab = {tok: idx for idx, tok in enumerate(vocab_lines)}
        else:
            from transformers import AutoTokenizer

            try:
                hf_tok = AutoTokenizer.from_pretrained(str(vocab_path_or_model), local_files_only=True)
            except Exception:
                hf_tok = AutoTokenizer.from_pretrained(str(vocab_path_or_model))
            self.vocab = dict(hf_tok.get_vocab())

        self.pad_id: int = self.vocab.get("[PAD]", 0)
        self.unk_id: int = self.vocab.get("[UNK]", 100)
        self.cls_id: int = self.vocab.get("[CLS]", 101)
        self.sep_id: int = self.vocab.get("[SEP]", 102)

    def save_vocab(self, dest_path: Path) -> None:
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        ordered = [""] * (max(self.vocab.values()) + 1)
        for k, idx in self.vocab.items():
            ordered[idx] = k
        dest_path.write_text("\n".join(ordered) + "\n", encoding="utf-8")

    def encode_pairs(
        self,
        up_texts: Sequence[str],
        down_texts: Sequence[str],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Encode ordered `(up_texts, down_texts)` into `(input_ids, attention_mask, token_type_ids)`
        each of shape `(B, 18)` and dtype `np.int64`.
        """
        n = len(up_texts)
        if n != len(down_texts):
            raise ValueError(f"Mismatched up_texts ({n}) and down_texts ({len(down_texts)})")

        max_len = self.max_length
        input_ids = np.full((n, max_len), self.pad_id, dtype=np.int64)
        attention_mask = np.zeros((n, max_len), dtype=np.int64)
        token_type_ids = np.zeros((n, max_len), dtype=np.int64)

        vocab_get = self.vocab.get
        unk = self.unk_id
        cls_id = self.cls_id
        sep_id = self.sep_id

        for i in range(n):
            u = up_texts[i][:MAX_LINE_LEN]
            v = down_texts[i][:MAX_LINE_LEN]
            lu = len(u)
            lv = len(v)

            # Segment 0: [CLS] + up + [SEP]
            input_ids[i, 0] = cls_id
            for j, ch in enumerate(u):
                input_ids[i, 1 + j] = vocab_get(ch, unk)
            sep1_pos = 1 + lu
            input_ids[i, sep1_pos] = sep_id

            # Segment 1: down + [SEP]
            seg1_start = sep1_pos + 1
            for j, ch in enumerate(v):
                input_ids[i, seg1_start + j] = vocab_get(ch, unk)
            sep2_pos = seg1_start + lv
            input_ids[i, sep2_pos] = sep_id

            total_len = sep2_pos + 1
            attention_mask[i, :total_len] = 1
            token_type_ids[i, seg1_start:total_len] = 1

        return input_ids, attention_mask, token_type_ids
