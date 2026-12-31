"""Classical Chinese Dynamic UPOS, Word Boundaries & Rhythm Engine (§5.1.2, §6.2).

Uses `KoichiYasuoka/roberta-classical-chinese-base-upos` (Apache-2.0):
- Exports an ONNX Runtime INT8 quantized model (`data/models/upos_int8.onnx`)
  with eager attention + full operator quantization (~101.6 MB) and compact
  character vocabulary metadata (`data/models/upos_meta.json`).
- Maps the 83 fine classical Chinese tags (`B-/I-` prefixes + UD UPOS + morphological
  features like `Polarity=Neg`, `Case=Loc`, `Case=Tem`, `NameType=Geo/Prs`) to:
  - 12 coarse UPOS IDs (`0..11`)
  - 7-bit function-word bitmask (`func_mask`, bit `i` = `1 << i`)
  - Sentence-level negation polarity flag (`has_neg_polarity` / `neg_flag`)
  - Poetic word spans (`word_spans`), rhythm string (`rhythm_str`, e.g. `"2-1-2"`,
    `"2-2-1"`, `"2-2-2-1"`, `"2-2-1-2"`), and 4-bit `rhythm_id` (`0..15`).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile

import numpy as np
import onnxruntime as ort

from cento.constants import (
    CLASSICAL_NEG_CHARS,
    EXTERNAL_DATA_DIR,
    FRAME_PRED_TAILS,
    FRAME_PREP_HEADS,
    FUNCTION_CHARS,
    FUNCTION_UPOS_IDS,
    MODELS_DIR,
    UD_TO_COARSE_UPOS,
)

PROFILE_SOURCES_DIR: Path = EXTERNAL_DATA_DIR / "profile_sources"
DEFAULT_HF_UPOS_DIR: Path = PROFILE_SOURCES_DIR / "roberta-classical-chinese-base-upos"
DEFAULT_ONNX_PATH: Path = MODELS_DIR / "upos_int8.onnx"
DEFAULT_META_PATH: Path = MODELS_DIR / "upos_meta.json"
DEFAULT_UD_KYOTO_PATH: Path = PROFILE_SOURCES_DIR / "lzh_kyoto-ud-test.conllu"

# Canonical 4-bit rhythm pattern table (`0..15`, fitting 4b signature slot in §2.2)
CANONICAL_RHYTHMS: tuple[str, ...] = (
    "2-2-1",      # 0: 5-char standard nominal/parallel tail-1
    "2-1-2",      # 1: 5-char standard S-V-O (e.g. 山光-悅-鳥性 / 潭影-空-人心)
    "1-2-2",      # 2: 5-char lead-1 + 2 + 2
    "1-1-2-1",    # 3: 5-char S-V + 2 + 1 (e.g. 國-破-山河-在)
    "1-1-1-2",    # 4: 5-char 1-1-1-2
    "2-1-1-1",    # 5: 5-char 2-1-1-1
    "3-2",        # 6: 5-char 3-2
    "2-2-2-1",    # 7: 7-char standard 2-2-2-1 (e.g. 天馬-來出-月支-窟 / 春風-飲餞-灞陵-原)
    "2-2-1-2",    # 8: 7-char standard 2-2-1-2 (e.g. 兩個-黃鸝-鳴-翠柳 / 即從-巴峽-穿-巫峽)
    "2-2-1-1-1",  # 9: 7-char 2-2-1-1-1
    "1-1-2-2-1",  # 10: 7-char 1-1-2-2-1
    "1-1-2-1-2",  # 11: 7-char 1-1-2-1-2
    "2-1-1-2-1",  # 12: 7-char 2-1-1-2-1 (e.g. 中巴-之-東-巴東-山)
    "2-1-1-1-2",  # 13: 7-char 2-1-1-1-2
    "2-1-2-2",    # 14: 7-char 2-1-2-2 (broken-waist / Zhe-Yao)
)
RHYTHM_TO_ID: dict[str, int] = {pat: idx for idx, pat in enumerate(CANONICAL_RHYTHMS)}
OTHER_RHYTHM_ID: int = 15


@dataclass(frozen=True, slots=True)
class UposTagResult:
    """Decoded dynamic UPOS, word spans, rhythm, and polarity for a single verse line."""

    fine_tags: tuple[str, ...]
    base_tags: tuple[str, ...]
    coarse_upos: tuple[int, ...]
    func_mask: int
    has_neg_polarity: bool
    word_spans: tuple[tuple[int, int], ...]
    rhythm_str: str
    rhythm_id: int


def export_upos_int8_onnx(
    hf_model_dir: Path | str = DEFAULT_HF_UPOS_DIR,
    onnx_output_path: Path | str = DEFAULT_ONNX_PATH,
    meta_output_path: Path | str | None = None,
) -> Path:
    """Export `KoichiYasuoka/roberta-classical-chinese-base-upos` to quantized ONNX INT8."""
    import onnx
    from onnxruntime.quantization import QuantType, quantize_dynamic
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    out_path = Path(onnx_output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = Path(meta_output_path) if meta_output_path is not None else out_path.with_name("upos_meta.json")

    src = str(hf_model_dir) if Path(hf_model_dir).is_dir() else "KoichiYasuoka/roberta-classical-chinese-base-upos"
    tok = AutoTokenizer.from_pretrained(src)
    mdl = AutoModelForTokenClassification.from_pretrained(src, attn_implementation="eager")
    mdl.eval()

    class _LogitsWrapper(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            return self.inner(input_ids=input_ids, attention_mask=attention_mask).logits

    dummy_ids = torch.tensor(
        [[tok.cls_token_id, 100, 101, 102, 103, 104, 105, 106, tok.sep_token_id]],
        dtype=torch.long,
    )
    dummy_mask = torch.ones_like(dummy_ids)

    with tempfile.NamedTemporaryFile(suffix=".onnx", dir="/tmp", delete=False) as tmp_f:
        tmp_fp32 = Path(tmp_f.name)

    try:
        torch.onnx.export(
            _LogitsWrapper(mdl),
            (dummy_ids, dummy_mask),
            str(tmp_fp32),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={
                "input_ids": {0: "batch", 1: "seq_len"},
                "attention_mask": {0: "batch", 1: "seq_len"},
                "logits": {0: "batch", 1: "seq_len"},
            },
            opset_version=17,
            dynamo=False,
        )
        quantize_dynamic(
            model_input=str(tmp_fp32),
            model_output=str(out_path),
            op_types_to_quantize=["MatMul", "Gemm"],
            per_channel=True,
            weight_type=QuantType.QInt8,
            extra_options={"DefaultTensorType": onnx.TensorProto.FLOAT},
        )
    finally:
        tmp_fp32.unlink(missing_ok=True)

    meta = {
        "cls_token_id": int(tok.cls_token_id),
        "sep_token_id": int(tok.sep_token_id),
        "unk_token_id": int(tok.unk_token_id),
        "pad_token_id": int(tok.pad_token_id),
        "id2label": {str(k): str(v) for k, v in mdl.config.id2label.items()},
        "vocab": tok.get_vocab(),
    }
    meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return out_path


def strip_bi_prefix(fine_label: str) -> tuple[str, str]:
    """Return `(bi_prefix, base_tag)` where `bi_prefix` is `'B'`, `'I'`, or `''`."""
    if fine_label.startswith("B-"):
        return "B", fine_label[2:]
    if fine_label.startswith("I-"):
        return "I", fine_label[2:]
    return "", fine_label


def fine_tag_to_coarse_id(fine_label: str) -> int:
    """Map one of the 83 fine UPOS labels to the 12 coarse UPOS IDs (`0..11`).

    In `lzh_kyoto`, adnominal/attributive adjectives (`白雲`, `高人`, `眾船`, `忙事`, `落木`)
    carry `VERB|...VerbForm=Part` (without `Polarity=Neg`), whereas dynamic/causative verbal
    predicates (`對酒`, `持杯`, `潭影空人心`) are plain `VERB` or predicative `VERB|Degree=Pos`.
    Mapping non-negative `VerbForm=Part` to `3` (`ADJ`) cleanly separates modifier-noun phrases
    (`ADJ+NOUN`) from verb-object phrases (`VERB+NOUN`).
    """
    _, base = strip_bi_prefix(fine_label)
    upos_head = base.split("|", 1)[0]
    if upos_head == "VERB" and "VerbForm=Part" in base and "Polarity=Neg" not in base:
        return 3
    return UD_TO_COARSE_UPOS.get(upos_head, 11)


def derive_poetic_spans_and_rhythm(
    text: str,
    fine_tags: tuple[str, ...] | list[str],
    coarse_ids: tuple[int, ...] | list[int],
) -> tuple[tuple[tuple[int, int], ...], str, int]:
    """Derive syntactic word spans and poetic rhythm pattern from `B-/I-` tags + coarse UPOS.

    1. Hard-binds explicit `B-/I-` morphological compounds (e.g. `月支`, `灞陵`, `巴東`).
    2. Within unmerged classical metrical slots (`[0:2]`, `[2:5]` for 5-char; `[0:2]`, `[2:4]`, `[4:7]`
       for 7-char), groups modifier+noun (`NOUN+NOUN`, `NUM+NOUN`, stative+`NOUN`) and parallel
       predicates (`VERB+VERB`, `ADV+VERB`) while keeping subject+verb (`NOUN/PRON + VERB`)
       and verb+object (`VERB + [NOUN+NOUN]`, e.g. `悅-鳥性` -> `2-1-2`) cleanly separated.
    """
    L = len(text)
    if L == 0:
        return (), "", OTHER_RHYTHM_ID

    # Step 1: Hard B-/I- bindings (`merge_right[i] == True` means pos i merges with pos i+1)
    merge_right = [False] * max(0, L - 1)
    for i in range(L - 1):
        if fine_tags[i + 1].startswith("I-"):
            merge_right[i] = True

    def _is_locked(pos: int) -> bool:
        return (pos > 0 and merge_right[pos - 1]) or (pos < L - 1 and merge_right[pos])

    def _can_pair_2slot(a: int) -> bool:
        ca, cb = coarse_ids[a], coarse_ids[a + 1]
        fa, fb = fine_tags[a], fine_tags[a + 1]
        # Pure function particles (`之`, `而`, `乎`, `者`, `也`) stay atomic
        if ca in (8, 9, 10) or cb in (9, 10) or text[a] in "之而乎者也哉焉矣" or text[a + 1] in "之而乎者也哉焉矣":
            return False
        # Nominal / numeral / proper-noun / attributive-adjective + noun compound (e.g. 山光, 天馬, 白雲, 高人, 兩個)
        if ca in (0, 1, 3, 5) and cb in (0, 1, 5):
            return True
        # Stative/participial modifier + Noun
        if ca == 2 and cb in (0, 1) and ("Degree=" in fa or "VerbForm=Part" in fa):
            return True
        # 2-char Verb-Object disyllabic cadence at metrical 2-char slots (e.g. 對酒-當歌, 行樂-及時, 持杯-收水, 烹葵)
        if ca == 2 and cb in (0, 1) and text[a] not in "有無為爲是":
            return True
        # Parallel or adverb+verb 2-char predicate (e.g. 來出, 飲餞, 雙飛, 即從, 便下)
        if ca in (2, 3, 4, 7) and cb in (2, 3):
            return True
        return False

    def _group_tail3(a: int) -> None:
        # Positions a, a+1, a+2 (tail 3-char cadence of 5-char or 7-char verse)
        if _is_locked(a) or _is_locked(a + 1) or _is_locked(a + 2):
            return
        c0, c1, c2 = coarse_ids[a], coarse_ids[a + 1], coarse_ids[a + 2]
        # 1-2 Verb/Preposition + 2-char Nominal/Modified Object (e.g. 悅-鳥性, 空-人心, 鳴-翠柳, 穿-巫峽, 入-深林)
        if c0 in (2, 7, 8, 9) and c1 in (0, 1, 3, 5) and c2 in (0, 1):
            merge_right[a + 1] = True
            return
        if c0 in (2, 7, 8) and c1 == 2 and c2 in (0, 1) and ("Degree=" in fine_tags[a + 1] or "VerbForm=Part" in fine_tags[a + 1]):
            merge_right[a + 1] = True
            return
        # 1-2 Noun/Pronoun Subject + Neg/Adv + Verb Predicate in tail-3 (e.g. 歌-不成, 時-已晚, 水-不去, 月-無說)
        if c0 in (0, 1, 6) and (c1 in (4, 7) or text[a + 1] in "不無未莫已旋欲豈可自轉更") and c2 in (2, 3):
            merge_right[a + 1] = True
            return
        # 2-1 Nominal Subject/Modifier + Monosyllabic Predicate/Head (e.g. 山河-在, 草木-深, 雙飛-翼, 一點-通)
        if (c0 in (0, 1, 3, 5) and c1 in (0, 1, 5)) or (c0 in (4, 5) and c1 == 2 and c2 in (0, 1)):
            if text[a] not in "之而乎者也" and text[a + 1] not in "之而乎者也":
                merge_right[a] = True
                return
        # 1-2 Adverb + 2-char Reduplicated/Compound Predicate (e.g. 空-悠悠, 不-復返)
        if c0 == 4 and c1 in (2, 3, 4) and c2 in (2, 3):
            merge_right[a + 1] = True

    if L == 5:
        if not _is_locked(0) and not _is_locked(1) and _can_pair_2slot(0):
            merge_right[0] = True
        _group_tail3(2)
    elif L == 7:
        if not _is_locked(0) and not _is_locked(1) and _can_pair_2slot(0):
            merge_right[0] = True
        if not _is_locked(2) and not _is_locked(3) and _can_pair_2slot(2):
            merge_right[2] = True
        _group_tail3(4)

    spans: list[tuple[int, int]] = []
    start = 0
    for i in range(L - 1):
        if not merge_right[i]:
            spans.append((start, i + 1))
            start = i + 1
    spans.append((start, L))

    rhythm_str = "-".join(str(e - s) for s, e in spans)
    rhythm_id = RHYTHM_TO_ID.get(rhythm_str, OTHER_RHYTHM_ID)
    return tuple(spans), rhythm_str, rhythm_id


def detect_prepositional_frame_slots(norm_text: str) -> tuple[set[int], set[int]]:
    """Identify classical prepositional frame markers & nominalized inner object slots.

    Examples:
      - `高人以飲為忙事` (`pos 2='以'`, `pos 4='為'`) -> frame_markers={2, 4}, nominalized_slots={3} (`飲`)
      - `浮世除詩盡強名` (`pos 2='除'`, `pos 4='盡'`) -> frame_markers={2}, nominalized_slots={3} (`詩`)
      - `一水護田將綠繞` (`pos 4='將'`, `pos 6` verb)  -> frame_markers={4}, nominalized_slots={5} (`綠`)
    """
    L = len(norm_text)
    frame_markers: set[int] = set()
    nominalized_slots: set[int] = set()
    if L == 7:
        if norm_text[2] in FRAME_PREP_HEADS and norm_text[4] in FRAME_PRED_TAILS:
            frame_markers.add(2)
            if norm_text[4] in ("為", "爲", "作"):
                frame_markers.add(4)
            nominalized_slots.add(3)
        if norm_text[4] in ("將", "把", "以") and norm_text[5] not in FUNCTION_CHARS:
            frame_markers.add(4)
            nominalized_slots.add(5)
    elif L == 5:
        if norm_text[0] in FRAME_PREP_HEADS and norm_text[2] in FRAME_PRED_TAILS:
            frame_markers.add(0)
            if norm_text[2] in ("為", "爲", "作"):
                frame_markers.add(2)
            nominalized_slots.add(1)
        elif norm_text[1] in FRAME_PREP_HEADS and norm_text[3] in FRAME_PRED_TAILS:
            frame_markers.add(1)
            nominalized_slots.add(2)
    return frame_markers, nominalized_slots


def decode_upos_sequence(text: str, pred_label_ids: list[int] | np.ndarray, id2label: dict[int, str]) -> UposTagResult:
    """Convert raw token label IDs into `UposTagResult`."""
    fine_tags: list[str] = []
    base_tags: list[str] = []
    coarse_ids: list[int] = []
    func_mask = 0
    has_neg = False

    for pos, ch in enumerate(text):
        lbl = id2label[int(pred_label_ids[pos])]
        _, base = strip_bi_prefix(lbl)
        c_id = fine_tag_to_coarse_id(lbl)
        fine_tags.append(lbl)
        base_tags.append(base)
        coarse_ids.append(c_id)

        if c_id in FUNCTION_UPOS_IDS or ch in FUNCTION_CHARS:
            func_mask |= 1 << pos
        if "Polarity=Neg" in base or ch in CLASSICAL_NEG_CHARS:
            has_neg = True

    frame_markers, _ = detect_prepositional_frame_slots(text)
    for fp in frame_markers:
        func_mask |= 1 << fp

    spans, rhythm_str, rhythm_id = derive_poetic_spans_and_rhythm(text, fine_tags, coarse_ids)
    return UposTagResult(
        fine_tags=tuple(fine_tags),
        base_tags=tuple(base_tags),
        coarse_upos=tuple(coarse_ids),
        func_mask=func_mask,
        has_neg_polarity=has_neg,
        word_spans=spans,
        rhythm_str=rhythm_str,
        rhythm_id=rhythm_id,
    )


class ClassicalUposTagger:
    """Online ONNX Runtime INT8 tagger for classical Chinese character-level UPOS & rhythm."""

    def __init__(
        self,
        onnx_path: Path | str = DEFAULT_ONNX_PATH,
        meta_path: Path | str | None = None,
        intra_op_num_threads: int | None = None,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.meta_path = Path(meta_path) if meta_path is not None else self.onnx_path.with_name("upos_meta.json")

        if not self.onnx_path.is_file() or not self.meta_path.is_file():
            export_upos_int8_onnx(onnx_output_path=self.onnx_path, meta_output_path=self.meta_path)

        meta = json.loads(self.meta_path.read_text(encoding="utf-8"))
        self.cls_id: int = int(meta["cls_token_id"])
        self.sep_id: int = int(meta["sep_token_id"])
        self.unk_id: int = int(meta["unk_token_id"])
        self.pad_id: int = int(meta["pad_token_id"])
        self.vocab: dict[str, int] = {str(k): int(v) for k, v in meta["vocab"].items()}
        self.id2label: dict[int, str] = {int(k): str(v) for k, v in meta["id2label"].items()}

        threads = (
            int(intra_op_num_threads)
            if intra_op_num_threads and intra_op_num_threads > 0
            else max(1, (os.cpu_count() or 4) // 2)
        )
        sess_opts = ort.SessionOptions()
        sess_opts.intra_op_num_threads = threads
        sess_opts.inter_op_num_threads = 1
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )

    def tag_line(self, norm_text: str) -> UposTagResult:
        """Run `<2ms` single-line CPU ONNX INT8 inference and decode UPOS + poetic rhythm."""
        if not norm_text:
            return UposTagResult((), (), (), 0, False, (), "", OTHER_RHYTHM_ID)
        L = len(norm_text)
        ids = np.empty((1, L + 2), dtype=np.int64)
        ids[0, 0] = self.cls_id
        unk = self.unk_id
        voc = self.vocab
        for i, ch in enumerate(norm_text):
            ids[0, i + 1] = voc.get(ch, unk)
        ids[0, L + 1] = self.sep_id
        mask = np.ones((1, L + 2), dtype=np.int64)

        logits = self.session.run(["logits"], {"input_ids": ids, "attention_mask": mask})[0]
        preds = logits[0, 1 : L + 1].argmax(axis=-1)
        return decode_upos_sequence(norm_text, preds, self.id2label)

    def evaluate_lzh_kyoto(
        self,
        conllu_path: Path | str = DEFAULT_UD_KYOTO_PATH,
    ) -> dict[str, float | int]:
        """Evaluate Go/No-Go #2(a) (§6.2) on Universal Dependencies `lzh_kyoto` test set."""
        path = Path(conllu_path)
        if not path.is_file():
            raise FileNotFoundError(f"Missing UD Classical Chinese test file: {path}")

        sentences: list[list[tuple[str, str, str]]] = []
        cur: list[tuple[str, str, str]] = []
        for raw in path.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                if cur:
                    sentences.append(cur)
                    cur = []
                continue
            if raw.startswith("#"):
                continue
            parts = raw.split("\t")
            if len(parts) >= 6 and parts[0].isdigit():
                cur.append((parts[1], parts[3], parts[5]))
        if cur:
            sentences.append(cur)

        def _score_subset(sents: list[list[tuple[str, str, str]]]) -> tuple[int, float, float]:
            tot = 0
            coarse_ok = 0
            func_ok = 0
            for sent in sents:
                chars: list[str] = []
                gold_ids: list[int] = []
                for form, upos, feats in sent:
                    if upos == "PUNCT":
                        continue
                    g_id = (
                        3
                        if (upos == "VERB" and "VerbForm=Part" in feats and "Polarity=Neg" not in feats)
                        else UD_TO_COARSE_UPOS.get(upos, 11)
                    )
                    for ch in form:
                        chars.append(ch)
                        gold_ids.append(g_id)
                if not chars or len(chars) > 510:
                    continue
                L = len(chars)
                ids = np.empty((1, L + 2), dtype=np.int64)
                ids[0, 0] = self.cls_id
                for idx_c, ch in enumerate(chars):
                    ids[0, idx_c + 1] = self.vocab.get(ch, self.unk_id)
                ids[0, L + 1] = self.sep_id
                mask = np.ones((1, L + 2), dtype=np.int64)
                logits = self.session.run(["logits"], {"input_ids": ids, "attention_mask": mask})[0]
                preds = logits[0, 1 : L + 1].argmax(axis=-1)
                for g_id, p_raw in zip(gold_ids, preds):
                    p_id = fine_tag_to_coarse_id(self.id2label[int(p_raw)])
                    tot += 1
                    if p_id == g_id:
                        coarse_ok += 1
                    if (g_id in FUNCTION_UPOS_IDS) == (p_id in FUNCTION_UPOS_IDS):
                        func_ok += 1
            return tot, coarse_ok / max(1, tot), func_ok / max(1, tot)

        sents_5_7 = [
            s for s in sentences
            if len("".join(f for f, u, _ft in s if u != "PUNCT")) in (5, 7)
        ]

        all_n, all_coarse, all_func = _score_subset(sentences)
        s57_n, s57_coarse, s57_func = _score_subset(sents_5_7)
        return {
            "all_chars": all_n,
            "all_coarse_accuracy": all_coarse,
            "all_content_func_accuracy": all_func,
            "slice_5_7_chars": s57_n,
            "slice_5_7_coarse_accuracy": s57_coarse,
            "slice_5_7_content_func_accuracy": s57_func,
        }
