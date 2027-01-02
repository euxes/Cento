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

from collections import OrderedDict
from dataclasses import dataclass
import json
import os
from pathlib import Path
import tempfile
import threading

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
    """Decoded dynamic UPOS, word spans, rhythm, segments, and polarity for a single verse line."""

    fine_tags: tuple[str, ...]
    base_tags: tuple[str, ...]
    coarse_upos: tuple[int, ...]
    func_mask: int
    has_neg_polarity: bool
    word_spans: tuple[tuple[int, int], ...]
    rhythm_str: str
    rhythm_id: int
    segments: tuple[str, ...] = ()


# Authoritative closed set of pure classical Chinese monomorphemic / indivisible Lianmian words
# (`聯綿詞`, alliterative, rhyming, or transliterated disyllables that MUST NOT be decomposed
# character-by-character; strictly excludes analyzable coordinate compounds like `重疊/飄零/流落`).
CLASSICAL_LIANMIAN_UPOS: dict[str, int] = {
    # Dynamic / behavioral & simile verbal Lianmian words -> VERB (2)
    **dict.fromkeys(
        (
            "邂逅", "徘徊", "彷徨", "旁皇", "蹉跎", "躊躇", "躊躕", "猶豫", "猶預",
            "綢繆", "躑躅", "彷彿", "仿佛", "婆娑", "匍匐", "顛沛",
        ),
        2,
    ),
    # Stative / descriptive & atmospheric Lianmian words -> ADJ (3)
    **dict.fromkeys(
        (
            "逍遙", "從容", "倉皇", "依稀", "蕭條", "寂寞", "窈窕", "玲瓏", "繾綣",
            "蹣跚", "恍惚", "朦朧", "氤氳", "旖旎", "葳蕤", "崢嶸", "崔嵬", "嶙峋",
            "嵯峨", "澎湃", "潺湲", "漣漪", "浩渺", "渺茫", "蒼茫", "蕭瑟", "淅瀝",
            "滂沱", "闌珊", "惆悵", "憔悴", "慷慨",
        ),
        3,
    ),
    # Nominal / flora / fauna / gem / artifact / temporal Lianmian words -> NOUN (0)
    **dict.fromkeys(
        (
            "須臾", "芙蓉", "鴛鴦", "琵琶", "麒麟", "玻璃", "琉璃", "瑠璃", "珊瑚",
            "瑪瑙", "琥珀", "蝴蝶", "胡蝶", "蜻蜓", "蟋蟀", "蟾蜍", "鷓鴣", "鸚鵡",
            "鳳凰", "葡萄", "蒲桃", "苜蓿", "薔薇", "茱萸", "蒹葭", "菡萏", "芍藥",
            "芙蕖", "蜘蛛", "螳螂", "蜉蝣", "鸕鶿", "鷦鷯", "駱駝", "驊騮", "箜篌",
            "鞦韆", "秋千", "轆轤", "罘罳", "屠蘇", "醍醐", "袈裟",
        ),
        0,
    ),
}

# Classical fixed disyllabic titles, offices & nominal compounds whose initial character is often
# homographic with a verb/preposition/antonym morpheme (e.g. `使君`, `將軍`, `先師`, `先生`, `大夫`)
_FIXED_CLASSICAL_NOUN_COMPOUNDS: frozenset[str] = frozenset(
    {
        "使君", "太守", "刺史", "將軍", "丞相", "宰相", "司馬", "司徒", "司空",
        "尚書", "侍郎", "侍中", "御史", "給事", "舍人", "拾遺", "補闕", "校書",
        "主簿", "縣令", "長史", "參軍", "節度", "都督", "都護", "從事", "博士",
        "學士", "居士", "處士", "羽士", "道士", "先生", "夫子", "天子", "君王",
        "公主", "公子", "王孫", "大夫", "丈夫", "先師", "宗師", "先帝", "先王",
        "先君", "夫人", "大人", "丈人", "君子", "小人", "故人", "佳人", "美人",
        "麗人", "真人", "仙人", "山人", "道人", "上人", "高士", "名士", "方士",
        "衲子", "禪師", "法師", "大師", "國師", "禪老", "長老", "太師", "太傅",
        "太保", "太尉", "太史", "太常", "少府", "少尹", "少卿", "中書", "中丞",
        "郎中", "員外", "司業", "祭酒", "翰林", "樞密", "通判", "縣尉", "常侍",
        "散騎", "車騎", "驃騎",
    }
)

# Disambiguation sets for noun/verb homograph `騎` (qí = ride VERB vs jì = cavalry/rider NOUN)
_MOUNT_OBJECT_CHARS: frozenset[str] = frozenset("馬牛驢騾駒驄驥鶴鯨龍虎鳳鸞鹿象羊駝鯉")
_NOMINAL_CAVALRY_PREFIXES: frozenset[str] = frozenset(
    "無有鐵輕胡飛單千萬百數一兩雙匹精驍游遊邊番虜羌戎突羽獵從車驃散歸征驛連絲餘眾群孤殘小大勁悍勇健奇伏邏偵選良善好快怒驕嘶鳴"
)

_CLASSICAL_NUMERAL_CHARS: frozenset[str] = frozenset(
    "一二三四五六七八九十百千萬億半幾數雙兩"
)

_CLASSICAL_MEASURE_NOUNS: frozenset[str] = frozenset(
    "里層重片點曲杯枝朵葉尺丈頃畝步載年日夜聲行家處峰溪川陣場番盞首"
    "個隻張條幅卷篇門座間領匹頭尾口丸粒滴泓灣級疊株棵竿叢尊樽壺觴瓢碗盤封字句闋章架扇面頁寸尋仞升斗斛鈞斤銖分毫釐度次"
)

_COORDINATE_TAIL2_NOUNS: frozenset[str] = frozenset(
    {
        "湖海", "山川", "江山", "山水", "山河", "天地", "乾坤", "風雲", "風月",
        "風光", "風流", "風塵", "煙霞", "煙波", "雲山", "雲霄", "草木", "花鳥",
        "花木", "松竹", "桑麻", "池臺", "樓臺", "亭臺", "宮闕", "門庭", "庭院",
        "軒窗", "衣冠", "衣裳", "琴書", "詩書", "筆墨", "干戈", "舟楫", "歲月",
        "光陰", "年華", "功名", "富貴", "事業", "家國", "社稷", "兄弟", "弟兄",
        "父子", "兒女", "骨肉", "賓客", "知己", "情懷", "心事", "消息", "行藏",
        "生涯", "松柏", "桃李", "梅柳", "鷗鷺", "鴻雁", "猿鶴", "樓閣", "琴瑟",
    }
)

# Perceptual, cognitive, emotive & causative verbs that introduce a 2-char S-P clause in tail-3 (`見-春羞`)
_CLAUSE_TAKING_VERBS: frozenset[str] = frozenset(
    "見聞看聽知覺恐畏愁喜惜愛怪驚恨怕道說憶想疑望視觀羨任教遣使令識"
)

_TAIL_LEAD_PRED_CHARS: frozenset[str] = frozenset(
    "無有不未莫非豈寧盡但獨空徒猶尚還已欲宜應肯可須足漫聊頗最轉更亦暫常將方正初逾乍自直但"
)


def _quantize_upos_7bit_avx2_safe(
    fp32_onnx_path: Path,
    out_onnx_path: Path,
    calib_feed: dict[str, np.ndarray],
) -> None:
    """Fuse RoBERTa ops, slice unused final-layer `[CLS]/[SEP]` tokens, and export AVX2-safe ONNX (`~3.45ms`).

    1. Runs `optimize_model(..., model_type="bert")` (`EmbedLayerNormalization` + `Attention` + `SkipLayerNorm` +
       `BiasGelu`) and slices `[CLS]`/`[SEP]` (`[:, 1:-1, :]`) immediately after the final `Attention` node
       (3D-padded back at `logits` so `logits[:, 1:L+1]` is mathematically identical to `<1e-5`), keeping online
       single-line CPU latency `<3.6ms` even with `allow_spinning="0"` and `enable_cpu_mem_arena=False`.
    2. Quantizes non-final `Attention` nodes with scalar `QuantType.QUInt8` (eliminating `QAttention` per-channel
       `weight_scale[2304]` `x86_64 AVX2` drift) and `MatMul` nodes to 7-bit `QInt8(per_channel=True, reduce_range=True)`
       (`[-64, 64]`, `2 * 255 * 64 = 32640 <= 32767` -> strictly ZERO `VPMADDUBSW` overflow) with outlier micro-bypass.
    """
    import onnx
    from onnx import helper, numpy_helper
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.transformers.optimizer import optimize_model

    opt_tmp = out_onnx_path.with_suffix(".opt.tmp.onnx")
    pre_tmp = out_onnx_path.with_suffix(".pre.tmp.onnx")
    mid_tmp = out_onnx_path.with_suffix(".mid.tmp.onnx")
    try:
        opt = optimize_model(str(fp32_onnx_path), model_type="bert", num_heads=12, hidden_size=768)
        opt.save_model_to_file(str(opt_tmp))
        model = onnx.load(str(opt_tmp))

        attn_indices = [i for i, n in enumerate(model.graph.node) if n.op_type == "Attention"]
        excluded_attn: list[str] = []
        if attn_indices:
            last_a_idx = attn_indices[-1]
            last_a = model.graph.node[last_a_idx]
            last_a_name = last_a.name or f"Attention_{last_a_idx}"
            last_a.name = last_a_name
            excluded_attn.append(last_a_name)
            res_in, a_out = last_a.input[0], last_a.output[0]
            model.graph.initializer.extend(
                [
                    numpy_helper.from_array(np.array([1], dtype=np.int64), name="upos_sl_s1"),
                    numpy_helper.from_array(np.array([-1], dtype=np.int64), name="upos_sl_em1"),
                    numpy_helper.from_array(np.array([1], dtype=np.int64), name="upos_sl_ax1"),
                    numpy_helper.from_array(np.array([0, 1, 0, 0, 1, 0], dtype=np.int64), name="upos_pad6"),
                ]
            )
            for j in range(last_a_idx + 1, len(model.graph.node)):
                nd = model.graph.node[j]
                for k_i, inp in enumerate(nd.input):
                    if inp == a_out:
                        nd.input[k_i] = f"{a_out}_mid"
                    elif inp == res_in:
                        nd.input[k_i] = f"{res_in}_mid"
            for nd in model.graph.node:
                for o_i, out_n in enumerate(nd.output):
                    if out_n == "logits":
                        nd.output[o_i] = "logits_inner"
            model.graph.node.insert(
                last_a_idx + 1,
                helper.make_node("Slice", [res_in, "upos_sl_s1", "upos_sl_em1", "upos_sl_ax1"], [f"{res_in}_mid"]),
            )
            model.graph.node.insert(
                last_a_idx + 1,
                helper.make_node("Slice", [a_out, "upos_sl_s1", "upos_sl_em1", "upos_sl_ax1"], [f"{a_out}_mid"]),
            )
            model.graph.node.append(
                helper.make_node("Pad", ["logits_inner", "upos_pad6"], ["logits"], name="UPadLogits", mode="constant")
            )

        init_map = {init.name: init for init in model.graph.initializer}
        use_counts: dict[str, int] = {}
        for node in model.graph.node:
            for inp in node.input:
                if inp in init_map:
                    use_counts[inp] = use_counts.get(inp, 0) + 1

        mm_act_names: list[str] = []
        for node in model.graph.node:
            if node.op_type == "MatMul" and len(node.input) == 2 and node.input[1] in init_map:
                if "classifier" not in (node.name or "") and node.input[0] not in mm_act_names:
                    mm_act_names.append(node.input[0])

        act_outliers: dict[str, np.ndarray] = {}
        if mm_act_names:
            probe = onnx.ModelProto()
            probe.CopyFrom(model)
            existing_outs = {o.name for o in probe.graph.output}
            for aname in mm_act_names:
                if aname not in existing_outs:
                    probe.graph.output.append(helper.make_tensor_value_info(aname, onnx.TensorProto.FLOAT, None))
            so_cal = ort.SessionOptions()
            so_cal.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
            cal_sess = ort.InferenceSession(
                probe.SerializeToString(), sess_options=so_cal, providers=["CPUExecutionProvider"]
            )
            cal_outs = dict(zip(mm_act_names, cal_sess.run(mm_act_names, calib_feed)))
            del cal_sess, probe

            for aname, arr in cal_outs.items():
                cp = np.abs(arr.reshape(-1, arr.shape[-1])).max(axis=0)
                p90 = max(1e-6, float(np.percentile(cp, 90)))
                if float(cp.max()) >= 5.0 * p90:
                    cidx = np.where(cp > 2.2 * p90)[0]
                    if cidx.size > 14:
                        cidx = np.sort(cidx[np.argsort(cp[cidx])[-14:]])
                    act_outliers[aname] = cidx.astype(np.int64)

        new_nodes: list[onnx.NodeProto] = []
        excluded_mm: list[str] = []
        shared_bp: dict[str, tuple[str, str]] = {}
        for idx, node in enumerate(model.graph.node):
            if node.op_type in ("MatMul", "Gemm") and len(node.input) >= 2 and node.input[1] in init_map:
                w_name = node.input[1]
                w_arr = numpy_helper.to_array(init_map[w_name])
                if w_arr.ndim == 2 and w_arr.dtype == np.float32 and use_counts.get(w_name, 0) == 1:
                    nname = node.name or f"MM_{idx}"
                    if "classifier" in nname or w_arr.shape[-1] <= 128:
                        node.name = nname
                        excluded_mm.append(nname)
                        new_nodes.append(node)
                        continue
                    cidx = act_outliers.get(node.input[0]) if node.op_type == "MatMul" else None
                    if cidx is not None and cidx.size > 0:
                        x_name, orig_out = node.input[0], node.output[0]
                        model.graph.initializer.remove(init_map[w_name])
                        del init_map[w_name]
                        if x_name not in shared_bp:
                            km = np.ones(w_arr.shape[0], dtype=np.float32)
                            km[cidx] = 0.0
                            aid = len(shared_bp)
                            mn, in_n = f"ukm_{aid}", f"uoi_{aid}"
                            xm, xs = f"{x_name}_m_{aid}", f"{x_name}_s_{aid}"
                            model.graph.initializer.append(numpy_helper.from_array(km, name=mn))
                            model.graph.initializer.append(numpy_helper.from_array(cidx, name=in_n))
                            new_nodes.append(helper.make_node("Mul", [x_name, mn], [xm], name=f"UMask_{aid}"))
                            new_nodes.append(
                                helper.make_node("Gather", [x_name, in_n], [xs], name=f"UGather_{aid}", axis=-1)
                            )
                            shared_bp[x_name] = (xm, xs)
                        xm, xs = shared_bp[x_name]
                        wm = w_arr.copy()
                        wm[cidx, :] = 0.0
                        wmn, mo = f"{w_name}_m_{idx}", f"{orig_out}_m_{idx}"
                        model.graph.initializer.append(numpy_helper.from_array(wm, name=wmn))
                        new_nodes.append(helper.make_node("MatMul", [xm, wmn], [mo], name=nname))
                        wsn, yso, bmn = f"{w_name}_ws_{idx}", f"{orig_out}_ys_{idx}", f"{nname}_bp_{idx}"
                        model.graph.initializer.append(numpy_helper.from_array(w_arr[cidx, :], name=wsn))
                        new_nodes.append(helper.make_node("MatMul", [xs, wsn], [yso], name=bmn))
                        new_nodes.append(helper.make_node("Add", [mo, yso], [orig_out], name=f"UAdd_{idx}"))
                        excluded_mm.append(bmn)
                        continue
            new_nodes.append(node)

        del model.graph.node[:]
        model.graph.node.extend(new_nodes)
        onnx.save(model, str(pre_tmp))

        quantize_dynamic(
            model_input=str(pre_tmp),
            model_output=str(mid_tmp),
            op_types_to_quantize=["Attention"],
            nodes_to_exclude=excluded_attn,
            weight_type=QuantType.QUInt8,
            extra_options={"DefaultTensorType": onnx.TensorProto.FLOAT},
        )
        quantize_dynamic(
            model_input=str(mid_tmp),
            model_output=str(out_onnx_path),
            op_types_to_quantize=["MatMul", "Gemm"],
            nodes_to_exclude=excluded_mm,
            per_channel=True,
            reduce_range=True,
            weight_type=QuantType.QInt8,
            extra_options={"DefaultTensorType": onnx.TensorProto.FLOAT},
        )
    finally:
        opt_tmp.unlink(missing_ok=True)
        pre_tmp.unlink(missing_ok=True)
        mid_tmp.unlink(missing_ok=True)


def export_upos_int8_onnx(
    hf_model_dir: Path | str = DEFAULT_HF_UPOS_DIR,
    onnx_output_path: Path | str = DEFAULT_ONNX_PATH,
    meta_output_path: Path | str | None = None,
) -> Path:
    """Export `KoichiYasuoka/roberta-classical-chinese-base-upos` to AVX2-safe quantized ONNX (`[-64, 64]`/`QUInt8`)."""
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    out_path = Path(onnx_output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    meta_path = Path(meta_output_path) if meta_output_path is not None else out_path.with_name("upos_meta.json")

    src = str(hf_model_dir) if Path(hf_model_dir).is_dir() else "KoichiYasuoka/roberta-classical-chinese-base-upos"
    tok = AutoTokenizer.from_pretrained(src)
    mdl = AutoModelForTokenClassification.from_pretrained(src, attn_implementation="eager")
    mdl.eval()
    vocab = tok.get_vocab()

    pad_shift = int(tok.pad_token_id) + 1
    with torch.no_grad():
        pw = mdl.roberta.embeddings.position_embeddings.weight.data
        pw[:-pad_shift].copy_(pw[pad_shift:].clone())

    class _LogitsWrapper(torch.nn.Module):
        def __init__(self, inner: torch.nn.Module) -> None:
            super().__init__()
            self.inner = inner
            self.register_buffer("pos0", torch.arange(0, 512, dtype=torch.long).unsqueeze(0), persistent=False)

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            return self.inner(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=self.pos0[:, : input_ids.shape[1]],
            ).logits

    dummy_ids = torch.tensor(
        [[tok.cls_token_id, 100, 101, 102, 103, 104, 105, 106, tok.sep_token_id]],
        dtype=torch.long,
    )
    dummy_mask = torch.ones_like(dummy_ids)

    calib_verses = (
        "白雲千載空悠悠", "芳草萋萋鸚鵡洲", "兩個黃鸝鳴翠柳", "一行白鷺上青天",
        "國破山河在", "城春草木深", "孤帆遠影碧空盡", "唯見長江天際流",
        "無邊落木蕭蕭下", "不盡長江滾滾來", "明月松間照", "清泉石上流",
    )
    cls_id = int(tok.cls_token_id)
    sep_id = int(tok.sep_token_id)
    unk_id = int(tok.unk_token_id)
    pad_id = int(tok.pad_token_id)
    cal_ids = np.full((len(calib_verses), 9), pad_id, dtype=np.int64)
    cal_mask = np.zeros((len(calib_verses), 9), dtype=np.int64)
    for r_i, verse in enumerate(calib_verses):
        cal_ids[r_i, 0] = cls_id
        for c_i, ch in enumerate(verse):
            cal_ids[r_i, 1 + c_i] = int(vocab.get(ch, unk_id))
        cal_ids[r_i, 1 + len(verse)] = sep_id
        cal_mask[r_i, : 2 + len(verse)] = 1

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
            do_constant_folding=True,
            dynamo=False,
        )
        _quantize_upos_7bit_avx2_safe(
            tmp_fp32,
            out_path,
            {"input_ids": cal_ids, "attention_mask": cal_mask},
        )
    finally:
        tmp_fp32.unlink(missing_ok=True)

    meta = {
        "cls_token_id": cls_id,
        "sep_token_id": sep_id,
        "unk_token_id": unk_id,
        "pad_token_id": pad_id,
        "id2label": {str(k): str(v) for k, v in mdl.config.id2label.items()},
        "vocab": vocab,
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
    carry `VERB|...VerbForm=Part`, and predicative stative adjectives (`別易會難`, `花明月暗`,
    `醉鄉路穩`) carry `Degree=Pos` (`VERB|Degree=Pos` or `ADV|...Degree=Pos`) without `Polarity=Neg`.
    Mapping non-negative `VerbForm=Part` and `Degree=Pos` to `3` (`ADJ`) cleanly separates
    adjectival modifiers/predicates from dynamic verbal predicates (`對酒`, `持杯`, `悅鳥性`).
    """
    _, base = strip_bi_prefix(fine_label)
    upos_head = base.split("|", 1)[0]
    if "Polarity=Neg" not in base:
        if upos_head == "VERB" and "VerbForm=Part" in base:
            return 3
        if upos_head in ("VERB", "ADV") and "Degree=Pos" in base:
            return 3
    return UD_TO_COARSE_UPOS.get(upos_head, 11)


def _find_lianmian_spans(text: str) -> list[tuple[int, int]]:
    """Locate non-overlapping 2-char pure Lianmian word spans, prioritizing natural metrical beats."""
    L = len(text)
    if L < 2:
        return []
    if L == 2:
        order: tuple[int, ...] = (0,)
    elif L == 5:
        order = (0, 3, 2, 1)
    elif L == 7:
        order = (0, 2, 5, 4, 1, 3)
    else:
        order = tuple(range(L - 1))

    used = [False] * L
    found: list[tuple[int, int]] = []
    for s in order:
        if s + 1 < L and not used[s] and not used[s + 1]:
            if text[s : s + 2] in CLASSICAL_LIANMIAN_UPOS:
                used[s] = True
                used[s + 1] = True
                found.append((s, s + 2))
    found.sort()
    return found


def resolve_lexical_word_spans(
    length: int,
    spans: tuple[tuple[int, int], ...] | list[tuple[int, int]],
    coarse_upos: tuple[int, ...] | list[int] = (),
) -> tuple[tuple[int, int], ...]:
    """Resolve merged lexical word spans (e.g. tail-3 `[ADJ] + [NOUN+NOUN]` -> `(L-3, L)` like `舊湖海`)."""
    norm_spans = tuple((int(s), int(e)) for s, e in spans)
    if (
        length in (5, 7)
        and len(norm_spans) >= 2
        and len(coarse_upos) >= length
        and norm_spans[-2] == (length - 3, length - 2)
        and norm_spans[-1] == (length - 2, length)
        and int(coarse_upos[length - 3]) == 3
        and int(coarse_upos[length - 2]) in (0, 1)
        and int(coarse_upos[length - 1]) in (0, 1)
    ):
        return (*norm_spans[:-2], (length - 3, length))
    return norm_spans


def _segment_pattern_cuts(pattern: str, length: int) -> set[int] | None:
    parts = pattern.split("-")
    if not parts or not all(p.isdigit() for p in parts):
        return None
    nums = [int(p) for p in parts]
    if sum(nums) != length or any(n <= 0 for n in nums):
        return None
    cuts: set[int] = set()
    acc = 0
    for n in nums[:-1]:
        acc += n
        cuts.add(acc)
    return cuts


def derive_poetic_segments(
    length: int,
    spans: tuple[tuple[int, int], ...] | list[tuple[int, int]],
    rhythm_str: str,
    coarse_upos: tuple[int, ...] | list[int] = (),
    *,
    lexical_spans: tuple[tuple[int, int], ...] | list[tuple[int, int]] | None = None,
) -> tuple[str, ...]:
    """Derive natural classical metrical cadence segments strictly respecting `words` boundaries.

    Any candidate cadence that cuts inside a merged lexical word span `(ws < cut < we)`
    (e.g. `"2-2-1-2"` cutting inside `舊湖海` `[4, 7]` at `5`, or `"2-3"` cutting inside a
    cross-beat Lianmian span `[1, 3]` at `2`) is pruned.
    """
    if length <= 0 or not rhythm_str:
        return ()
    constraint_spans = (
        tuple((int(s), int(e)) for s, e in lexical_spans)
        if lexical_spans is not None
        else (
            resolve_lexical_word_spans(length, spans, coarse_upos)
            if coarse_upos
            else tuple((int(s), int(e)) for s, e in spans)
        )
    )
    cuts = {e for _, e in spans[:-1]}
    macro = rhythm_str
    if length == 7:
        if 2 in cuts and 4 in cuts:
            macro = "2-2-3"
        elif 1 in cuts and 3 in cuts and 5 in cuts and 2 not in cuts:
            macro = "1-2-2-2"
        elif 2 in cuts and 3 in cuts and 5 in cuts and 4 not in cuts:
            macro = "2-1-2-2"
        elif 4 in cuts and 1 in cuts and 2 not in cuts and 3 not in cuts:
            macro = "1-3-3"
        elif 4 in cuts and not any(ws < 2 < we for ws, we in constraint_spans):
            macro = "2-2-3"
    elif length == 5:
        if 1 in cuts and 3 in cuts and 2 not in cuts:
            macro = "1-2-2"
        elif 2 in cuts:
            macro = "2-3"
        elif 3 in cuts and 2 not in cuts:
            macro = "3-2"

    raw_candidates = (macro,) if macro == rhythm_str else (macro, rhythm_str)
    valid: list[str] = []
    for cand in raw_candidates:
        c_cuts = _segment_pattern_cuts(cand, length)
        if c_cuts is None:
            continue
        if any(ws < cut < we for ws, we in constraint_spans for cut in c_cuts):
            continue
        if cand not in valid:
            valid.append(cand)

    if not valid and constraint_spans and sum(e - s for s, e in constraint_spans) == length:
        valid.append("-".join(str(e - s) for s, e in constraint_spans))
    return tuple(valid)


def derive_poetic_spans_and_rhythm(
    text: str,
    fine_tags: tuple[str, ...] | list[str],
    coarse_ids: tuple[int, ...] | list[int],
) -> tuple[tuple[tuple[int, int], ...], str, int]:
    """Derive syntactic word spans and poetic rhythm pattern from `B-/I-` tags + coarse UPOS.

    1. Hard-binds explicit `B-/I-` morphological compounds (e.g. `月支`, `灞陵`, `巴東`) and fixed
       classical disyllabic titles/compounds (e.g. `使君`, `先生`, `將軍`).
    2. Within unmerged classical metrical 2-char slots (`[0:2]` for 5-char; `[0:2]`, `[2:4]` for 7-char),
       forms natural 2-char cadences across modifier+noun (`山光`, `何人`), subject+predicate (`花明`,
       `月暗`, `鴉啼`, `影亂`, `路穩`, `雲黯`), verb+object (`對酒`, `尋章`), verb+complement / parallel
       predicates (`別易`, `會難`, `履堅`, `來出`, `漸老`), and prep+object (`以飲`).
    3. Within the tail 3-char cadence (`[2:5]` for 5-char; `[4:7]` for 7-char), resolves natural `1-2`
       or `2-1` (or `3`) sub-cadences without collapsing into `1-1-1` fragments.
    """
    L = len(text)
    if L == 0:
        return (), "", OTHER_RHYTHM_ID

    # Step 1: Hard B-/I- bindings (`merge_right[i] == True` means pos i merges with pos i+1)
    merge_right = [False] * max(0, L - 1)
    for i in range(L - 1):
        if fine_tags[i + 1].startswith("I-"):
            merge_right[i] = True

    # Step 1b: Indivisible classical Lianmian words take highest lexical span precedence
    lm_spans = _find_lianmian_spans(text)
    lm_locked_pos: set[int] = set()
    for ls, le in lm_spans:
        if ls > 0:
            merge_right[ls - 1] = False
        merge_right[ls] = True
        if ls + 1 < L - 1:
            merge_right[ls + 1] = False
        lm_locked_pos.add(ls)
        lm_locked_pos.add(le - 1)

    def _is_locked(pos: int) -> bool:
        return pos in lm_locked_pos or (pos > 0 and merge_right[pos - 1]) or (pos < L - 1 and merge_right[pos])

    fixed_slots = (0, 3) if L == 5 else ((0, 2, 5) if L == 7 else ())
    for fs in fixed_slots:
        if fs + 1 < L and text[fs : fs + 2] in _FIXED_CLASSICAL_NOUN_COMPOUNDS:
            if not _is_locked(fs) and not _is_locked(fs + 1):
                merge_right[fs] = True

    def _can_pair_2slot(a: int) -> bool:
        ca, cb = coarse_ids[a], coarse_ids[a + 1]
        fa = fine_tags[a]
        # Pure structural conjunctions / modal particles (`之`, `而`, `乎`, `者`, `也`) stay atomic
        if ca in (9, 10) or cb in (9, 10) or text[a] in "之而乎者也哉焉矣" or text[a + 1] in "之而乎者也哉焉矣":
            return False
        if text[a] == text[a + 1]:
            return True
        # Nominal / numeral / proper-noun / pronoun / attributive-adjective + noun compound (山光, 白雲, 兩個, 何人)
        if ca in (0, 1, 3, 5, 6) and cb in (0, 1, 5):
            return True
        # Subject + Predicate 2-char metrical beat (花明, 月暗, 雲黯, 天低, 鴉啼, 影亂, 路穩)
        if ca in (0, 1, 6) and cb in (2, 3):
            return True
        # Stative/participial modifier + Noun
        if ca == 2 and cb in (0, 1) and ("Degree=" in fa or "VerbForm=Part" in fa):
            return True
        # 2-char Verb-Object disyllabic cadence at metrical 2-char slots (對酒, 作吏, 除詩, 抱節, 無邊)
        if ca == 2 and cb in (0, 1, 5, 6):
            return True
        # Verb-complement / parallel predicates / adverb+predicate (別易, 會難, 履堅, 來出, 飲餞, 漸老, 但知)
        if ca in (2, 3, 4, 5, 7) and cb in (2, 3, 7):
            return True
        # Preposition + nominalized/noun object in 2-char slot (以飲, 向晚, 臨水, 自古)
        if ca == 8 and cb in (0, 1, 2, 5, 6):
            return True
        return False

    def _group_tail3(a: int) -> None:
        # Positions a, a+1, a+2 (tail 3-char cadence of 5-char or 7-char verse)
        if _is_locked(a) or _is_locked(a + 1) or _is_locked(a + 2):
            if a > 0 and merge_right[a - 1] and not _is_locked(a + 1) and not _is_locked(a + 2):
                if _can_pair_2slot(a + 1):
                    merge_right[a + 1] = True
            return
        c0, c1, c2 = coarse_ids[a], coarse_ids[a + 1], coarse_ids[a + 2]
        ch0, ch1, ch2 = text[a], text[a + 1], text[a + 2]

        # 0) Reduplication AA in tail-3 (e.g. 空-悠悠 `1-2`, 蕭蕭-下 `2-1`)
        if ch1 == ch2 and ch1 not in "之而乎者也":
            merge_right[a + 1] = True
            return
        if ch0 == ch1 and ch0 not in "之而乎者也":
            merge_right[a] = True
            return

        # 1) 2-1 Clause/Phrase + sentence-final modal particle (e.g. 春去-也, 歸去-也)
        if (c2 == 10 or ch2 in "也矣乎哉焉耶兮耳歟邪") and ch0 not in "之而" and ch1 not in "之而":
            merge_right[a] = True
            return

        # 2a) 1-2 Verb/Adverb/Aux/Preposition + 2-char Nominal/Modified Object (悅-鳥性, 籠-輕霧, 作-右字, 寧-長策)
        if c0 in (2, 4, 7, 8, 9) and c1 in (0, 1, 3, 5, 6) and c2 in (0, 1):
            merge_right[a + 1] = True
            return
        if c0 in (2, 4, 7, 8) and c1 == 2 and c2 in (0, 1) and (
            "Degree=" in fine_tags[a + 1] or "VerbForm=Part" in fine_tags[a + 1]
        ):
            merge_right[a + 1] = True
            return

        # 2b) 1-2 Monosyllabic Adjectival Modifier + Coordinate/Fixed Disyllabic Noun (舊-湖海, 古-衣冠, 好-風光)
        if c0 == 3 and c1 in (0, 1) and c2 in (0, 1):
            tail2 = text[a + 1 : a + 3]
            if (
                tail2 in _COORDINATE_TAIL2_NOUNS
                or tail2 in _FIXED_CLASSICAL_NOUN_COMPOUNDS
                or ch0 in "舊新古故好佳美惡小大滿半共總盡獨別異諸群眾凡百"
            ):
                merge_right[a + 1] = True
                return

        # 3) 1-2 Noun/Pronoun Subject + Neg/Adv/Aux + Verb/Adj Predicate (天-將暮, 歌-不成, 時-已晚, 山-更幽)
        if c0 in (0, 1, 6) and (
            c1 in (4, 7)
            or "VerbForm=Conv" in fine_tags[a + 1]
            or ch1 in _TAIL_LEAD_PRED_CHARS
        ) and c2 in (2, 3):
            merge_right[a + 1] = True
            return

        # 4) 1-2 Negation/Adverb/Aux Lead + 2-char Predicate/Clause (無-可奈, 有-誰如, 宜-頻到, 足-晏眠, 不-復返)
        if (
            c0 in (4, 7)
            or (c0 == 2 and ("Polarity=Neg" in fine_tags[a] or ch0 in "有無莫未非"))
        ) and c1 in (2, 3, 4, 6, 7) and c2 in (2, 3):
            merge_right[a + 1] = True
            return

        # 5) V/Prep + Noun/Pron + V/Adj: perceptual/causative lead `1-2` (見-春羞) vs serial V-O + V `2-1` (如雪-亂, 開口-笑)
        if c0 in (2, 8) and c1 in (0, 1, 6) and c2 in (2, 3):
            if c0 == 2 and ch0 in _CLAUSE_TAKING_VERBS:
                merge_right[a + 1] = True
            else:
                merge_right[a] = True
            return

        # 6) 2-1 Disyllabic Nominal/Numeral/Compound-Predicate + Monosyllabic Tail (山河-在, 千里-目, 重疊-翠, 淺深-清, 雙飛-翼)
        if (
            (c0 in (0, 1, 3, 5, 6) and c1 in (0, 1, 5))
            or (c0 in (2, 3, 4, 5) and c1 in (2, 3) and c2 in (0, 1, 2, 3))
        ):
            if ch0 not in "之而乎者也" and ch1 not in "之而乎者也":
                merge_right[a] = True
                return

        # 7) Fallback anti-fragmentation guard when no medial particle (`之/而/於/于`) splits tail-3
        if ch0 not in "之而於于乎者也" and ch1 not in "之而於于乎者也" and ch2 not in "之而於于":
            if c0 in (2, 4, 7, 8, 9):
                merge_right[a + 1] = True
            else:
                merge_right[a] = True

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

    L = len(text)
    raw_coarse = tuple(coarse_ids)

    # a0) Unify internal `coarse_upos` across raw `B-/I-` locked morphological spans
    idx_bi = 0
    while idx_bi < L:
        if idx_bi + 1 < L and fine_tags[idx_bi + 1].startswith("I-"):
            end_bi = idx_bi + 1
            while end_bi < L and fine_tags[end_bi].startswith("I-"):
                end_bi += 1
            span_c = coarse_ids[idx_bi:end_bi]
            if len(set(span_c)) > 1:
                if fine_tags[idx_bi].startswith("B-"):
                    if set(span_c) <= {0, 1}:
                        uni_c = 1 if 1 in span_c else 0
                    elif set(span_c) <= {0, 1, 5} and not any(
                        text[k] in _CLASSICAL_NUMERAL_CHARS for k in range(idx_bi, end_bi)
                    ):
                        uni_c = 1 if 1 in span_c else 0
                    else:
                        uni_c = coarse_ids[end_bi - 1]
                        if uni_c in FUNCTION_UPOS_IDS and coarse_ids[idx_bi] not in FUNCTION_UPOS_IDS:
                            uni_c = coarse_ids[idx_bi]
                    for k in range(idx_bi, end_bi):
                        if text[k] in _CLASSICAL_NUMERAL_CHARS and coarse_ids[k] == 5 and uni_c in (0, 1):
                            continue
                        coarse_ids[k] = uni_c
                        if uni_c not in FUNCTION_UPOS_IDS and text[k] not in FUNCTION_CHARS:
                            func_mask &= ~(1 << k)
                elif (
                    end_bi - idx_bi == 2
                    and fine_tags[idx_bi] == "VERB|VerbForm=Part"
                    and coarse_ids[end_bi - 1] in (0, 1)
                ):
                    # Lexicalized Compound Noun split as `VERB|VerbForm=Part + I-NOUN/PROPN` (e.g. `織女`)
                    uni_c = coarse_ids[end_bi - 1]
                    coarse_ids[idx_bi] = uni_c
                    func_mask &= ~(1 << idx_bi)
            idx_bi = end_bi
        else:
            idx_bi += 1

    # a1) Pure classical Lianmian words: lock word-internal `coarse_upos` to word-level UPOS
    lm_spans = _find_lianmian_spans(text)
    lm_positions: set[int] = set()
    for ls, le in lm_spans:
        w_lm = text[ls:le]
        target_u = CLASSICAL_LIANMIAN_UPOS[w_lm]
        if w_lm == "躑躅" and raw_coarse[ls] in (0, 1) and raw_coarse[ls + 1] in (0, 1):
            target_u = 0
        for k in range(ls, le):
            coarse_ids[k] = target_u
            func_mask &= ~(1 << k)
            lm_positions.add(k)

    # a2) Fixed classical disyllabic titles & nominal compounds (e.g. `使君`, `先師`, `先生` -> `[NOUN, NOUN]`)
    fixed_slots = (0,) if L == 2 else ((0, 3) if L == 5 else ((0, 2, 5) if L == 7 else ()))
    for fs in fixed_slots:
        if (
            fs + 1 < L
            and fs not in lm_positions
            and (fs + 1) not in lm_positions
            and text[fs : fs + 2] in _FIXED_CLASSICAL_NOUN_COMPOUNDS
        ):
            coarse_ids[fs] = 0
            coarse_ids[fs + 1] = 0
            func_mask &= ~((1 << fs) | (1 << (fs + 1)))

    # a3) Noun/Verb homograph `騎` disambiguation (`無騎/鐵騎/輕騎/千騎` jì=NOUN vs `騎馬/騎鶴` qí=VERB;
    #     prevents `VerbForm=Part -> ADJ(3)` corruption on nominal cavalry & compound slots)
    for pos, ch in enumerate(text):
        if ch != "騎" or pos in lm_positions:
            continue
        takes_mount_obj = (
            pos + 1 < L
            and text[pos + 1] in _MOUNT_OBJECT_CHARS
            and not (L == 7 and pos in (1, 3))
            and not (L == 5 and pos == 1)
        )
        in_nominal_cavalry_slot = (
            pos > 0
            and text[pos - 1] in _NOMINAL_CAVALRY_PREFIXES
            and (
                (L == 7 and pos in (1, 3, 5, 6))
                or (L == 5 and pos in (1, 3, 4))
                or (L == 2 and pos == 1)
            )
            and not takes_mount_obj
        )
        if in_nominal_cavalry_slot:
            coarse_ids[pos] = 0
            func_mask &= ~(1 << pos)
        elif coarse_ids[pos] == 3:
            coarse_ids[pos] = 2 if takes_mount_obj else 0
            func_mask &= ~(1 << pos)

    # b) Numeral (`NUM=5`) + monosyllabic classical measure classifier + Noun (`0/1`) -> `0 (NOUN)`
    #    Eliminates false `VerbForm=Part` / `Degree=Pos` -> `ADJ(3)` drift on `更上一層樓` (`層=NOUN`)!
    for pos in range(1, L - 1):
        if pos in lm_positions:
            continue
        if (coarse_ids[pos - 1] == 5 or text[pos - 1] in _CLASSICAL_NUMERAL_CHARS) and (
            text[pos] in _CLASSICAL_MEASURE_NOUNS
        ):
            next_is_nominal = coarse_ids[pos + 1] in (0, 1) or (
                pos in (1, 3)
                and pos + 2 < L
                and coarse_ids[pos + 1] == 3
                and coarse_ids[pos + 2] in (0, 1)
            )
            if next_is_nominal:
                if text[pos - 1] not in lm_positions and text[pos - 1] in _CLASSICAL_NUMERAL_CHARS:
                    coarse_ids[pos - 1] = 5
                    func_mask &= ~(1 << (pos - 1))
                coarse_ids[pos] = 0
                func_mask &= ~(1 << pos)

    # c) Temporal/antiquity attributive modifiers (`舊/新/古/故`) preceding nominal heads -> `3 (ADJ)`
    #    (e.g. `使君家世【舊】湖海` where `lzh_kyoto` tags `舊` as `NOUN|Case=Tem`)
    waist = 2 if L == 5 else (4 if L == 7 else -1)
    if (
        waist >= 0
        and waist not in lm_positions
        and text[waist] in "舊新古故"
        and coarse_ids[waist] == 0
        and coarse_ids[waist + 1] in (0, 1)
        and coarse_ids[waist + 2] in (0, 1)
        and text[waist + 1] not in "今昔古新舊故"
    ):
        coarse_ids[waist] = 3

    mod_slots = (0,) if L == 5 else ((0, 2) if L == 7 else ())
    for ms in mod_slots:
        if (
            ms not in lm_positions
            and text[ms] in "舊新故"
            and coarse_ids[ms] == 0
            and coarse_ids[ms + 1] in (0, 1)
            and text[ms + 1] not in "今昔古新舊故時年歲日夜朝暮"
        ):
            coarse_ids[ms] = 3

    # Causative / transitive verbal promotion at waist predicate slot ([S:2] + V_caus + [O:NOUN+NOUN], e.g. 潭影-空-人心)
    if (
        waist > 0
        and waist not in lm_positions
        and base_tags[waist] == "VERB|Degree=Pos"
        and not fine_tags[waist].startswith(("B-", "I-"))
        and coarse_ids[waist - 1] in (0, 1)
        and coarse_ids[waist + 1] in (0, 1)
        and coarse_ids[waist + 2] in (0, 1)
        and not fine_tags[waist + 1].startswith("I-")
    ):
        coarse_ids[waist] = 2

    frame_markers, _ = detect_prepositional_frame_slots(text)
    for fp in frame_markers:
        if fp not in lm_positions:
            func_mask |= 1 << fp

    spans, rhythm_str, rhythm_id = derive_poetic_spans_and_rhythm(text, fine_tags, coarse_ids)
    lexical_spans = resolve_lexical_word_spans(L, spans, coarse_ids)
    segments = derive_poetic_segments(L, spans, rhythm_str, coarse_ids, lexical_spans=lexical_spans)
    return UposTagResult(
        fine_tags=tuple(fine_tags),
        base_tags=tuple(base_tags),
        coarse_upos=tuple(coarse_ids),
        func_mask=func_mask,
        has_neg_polarity=has_neg,
        word_spans=spans,
        rhythm_str=rhythm_str,
        rhythm_id=rhythm_id,
        segments=segments,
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
        sess_opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        sess_opts.enable_cpu_mem_arena = False
        sess_opts.enable_mem_pattern = False
        sess_opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self._mask_cache: dict[int, np.ndarray] = {
            7: np.ones((1, 7), dtype=np.int64),
            9: np.ones((1, 9), dtype=np.int64),
        }
        self._cache_lock = threading.Lock()
        self._line_cache: OrderedDict[str, UposTagResult] = OrderedDict()
        self._line_cache_max: int = 2048
        self.session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=sess_opts,
            providers=["CPUExecutionProvider"],
        )

    def tag_line(self, norm_text: str) -> UposTagResult:
        """Run single-line CPU ONNX INT8 inference with bounded immutable result cache and decode UPOS + rhythm."""
        if not norm_text:
            return UposTagResult((), (), (), 0, False, (), "", OTHER_RHYTHM_ID)
        with self._cache_lock:
            cached = self._line_cache.get(norm_text)
            if cached is not None:
                self._line_cache.move_to_end(norm_text)
                return cached

        L = len(norm_text)
        ids = np.empty((1, L + 2), dtype=np.int64)
        ids[0, 0] = self.cls_id
        unk = self.unk_id
        voc = self.vocab
        for i, ch in enumerate(norm_text):
            ids[0, i + 1] = voc.get(ch, unk)
        ids[0, L + 1] = self.sep_id
        mask = self._mask_cache.get(L + 2)
        if mask is None:
            mask = np.ones((1, L + 2), dtype=np.int64)
            self._mask_cache[L + 2] = mask

        logits = self.session.run(["logits"], {"input_ids": ids, "attention_mask": mask})[0]
        preds = logits[0, 1 : L + 1].argmax(axis=-1)
        res = decode_upos_sequence(norm_text, preds, self.id2label)
        with self._cache_lock:
            self._line_cache[norm_text] = res
            self._line_cache.move_to_end(norm_text)
            if len(self._line_cache) > self._line_cache_max:
                self._line_cache.popitem(last=False)
        return res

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
                        if (
                            "Polarity=Neg" not in feats
                            and (
                                (upos == "VERB" and "VerbForm=Part" in feats)
                                or (upos in ("VERB", "ADV") and "Degree=Pos" in feats)
                            )
                        )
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
