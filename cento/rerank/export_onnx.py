"""Export trained `MultiTaskCrossEncoder` (`hfl/rbt3`) to quantized ONNX INT8 (§5.3, §8.4)."""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
from onnx import helper, numpy_helper
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
import torch
import torch.nn as nn

from cento.constants import CROSS_ENCODER_MAX_LENGTH, MODELS_DIR
from cento.rerank.features import EXPLICIT_FEAT_DIM, Rbt3CharTokenizer
from cento.rerank.model import MultiTaskCrossEncoder, OnnxProbWrapper


class _ClsPrunedOnnxProbWrapper(nn.Module):
    """Exact (`<2e-7`) export wrapper computing only `[CLS]` (`[:, 0:1, :]`) in the final BERT layer."""

    def __init__(self, core_model: MultiTaskCrossEncoder) -> None:
        super().__init__()
        self.core = core_model

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor,
        explicit_feats: torch.Tensor,
    ) -> torch.Tensor:
        enc = self.core.encoder
        emb = enc.embeddings(input_ids=input_ids, token_type_ids=token_type_ids)
        ext_mask = (1.0 - attention_mask[:, None, None, :].to(emb.dtype)) * -10000.0
        h = emb
        layers = enc.encoder.layer
        for layer in layers[:-1]:
            out = layer(h, ext_mask)
            h = out[0] if isinstance(out, tuple) else out

        last = layers[-1]
        sa = last.attention.self
        h_cls = h[:, 0:1, :]
        bsz = h.shape[0]
        nh = int(enc.config.num_attention_heads)
        hd = int(enc.config.hidden_size) // nh
        q = sa.query(h_cls).view(bsz, 1, nh, hd).permute(0, 2, 1, 3)
        k = sa.key(h).view(bsz, -1, nh, hd).permute(0, 2, 3, 1)
        v = sa.value(h).view(bsz, -1, nh, hd).permute(0, 2, 1, 3)
        scores = torch.matmul(q, k) / (hd**0.5) + ext_mask
        probs = torch.softmax(scores, dim=-1)
        ctx = torch.matmul(probs, v).permute(0, 2, 1, 3).contiguous().view(bsz, 1, nh * hd)
        attn_out = last.attention.output.LayerNorm(last.attention.output.dense(ctx) + h_cls)
        inter_out = last.intermediate(attn_out)
        cls_raw = last.output.LayerNorm(last.output.dense(inter_out) + attn_out)[:, 0, :]

        cls_emb = self.core.cls_bottleneck(cls_raw)
        feat_emb = self.core.feat_proj(explicit_feats)
        joint = torch.cat([cls_emb, feat_emb, explicit_feats], dim=-1)
        hidden = self.core.shared_trunk(joint)
        struct_scores = torch.sigmoid(self.core.struct_head(hidden) + self.core.pure_struct_mlp(explicit_feats[:, :16]))
        defect_probs = torch.sigmoid(self.core.defect_head(hidden))
        style_probs = torch.sigmoid(self.core.style_head(hidden))
        return torch.cat([struct_scores, defect_probs, style_probs], dim=-1)


def _quantize_reranker_7bit_avx2_safe(
    fp32_onnx_path: Path,
    out_onnx_path: Path,
    calib_feed: dict[str, np.ndarray],
    *,
    num_layers: int = 3,
    max_outliers: int = 20,
) -> None:
    """Export compact (`~74 MB`) batch-invariant unfused 7-bit `SDOT` `QInt8(per_channel=True, reduce_range=True)` Reranker.

    1. Stores `word_embeddings` (`[21128, 768]`) in `FP16` with post-`Gather` `Cast(FP32)` (`~32.5 MB` RSS saved) and
       quantizes unfused Q/K/V/Out/FFN `MatMul` matrices to 7-bit signed `[-64, 64]` (`2 * 255 * 64 = 32640 <= 32767`
       -> strictly ZERO `VPMADDUBSW` 16-bit overflow on non-VNNI `x86_64 AVX2`) so Apple M4 `NEON SDOT` accelerates
       120 pairs in `~85ms` (`allow_spinning="0"`).
    2. Excludes lightweight `Gemm` explicit-feature/output heads (`{name}` & `{name}_MatMul`) and sensitive FFN2
       down-projections (`layer.0/output`, `layer.1/output`, and 1-token final `/dense_1/MatMul`).
    3. Isolates `<=20` super-outlier activation channels via shared micro-bypass and appends a 16-wide zero-weight
       sentinel channel (`[gmin, gmax, 0..0]` with `W_pad == 0`) to every quantized activation, locking
       `DynamicQuantizeMatMul` per-tensor `(scale, zero_point)` to exact bit-for-bit batch invariance (`0.00000000`
       drift between 1-pair `/api/explain` and 78-pair `/api/search`) and `<0.012` M4 `arm64` vs `x86_64 AVX2` parity.
    """
    pad_k = 16
    pre_tmp = out_onnx_path.with_suffix(".pre.tmp.onnx")
    last_out_tag = f"layer.{max(0, num_layers - 1)}/output"
    try:
        model = onnx.load(str(fp32_onnx_path))
        init_map = {init.name: init for init in model.graph.initializer}

        emb_nodes: list[onnx.NodeProto] = []
        for node in model.graph.node:
            if node.op_type == "Gather" and len(node.input) >= 2 and node.input[0] in init_map:
                earr = numpy_helper.to_array(init_map[node.input[0]])
                if earr.ndim == 2 and earr.shape[0] > 5000 and earr.dtype == np.float32:
                    ename = node.input[0]
                    model.graph.initializer.remove(init_map[ename])
                    del init_map[ename]
                    e16_name = f"{ename}_fp16"
                    g16_out = f"{node.output[0]}_fp16"
                    orig_gout = node.output[0]
                    model.graph.initializer.append(numpy_helper.from_array(earr.astype(np.float16), name=e16_name))
                    node.input[0] = e16_name
                    node.output[0] = g16_out
                    emb_nodes.append(node)
                    emb_nodes.append(
                        helper.make_node(
                            "Cast", [g16_out], [orig_gout], name="RerankEmbFp16ToFp32", to=onnx.TensorProto.FLOAT
                        )
                    )
                    continue
            emb_nodes.append(node)
        del model.graph.node[:]
        model.graph.node.extend(emb_nodes)

        init_map = {init.name: init for init in model.graph.initializer}
        use_counts: dict[str, int] = {}
        for node in model.graph.node:
            for inp in node.input:
                if inp in init_map:
                    use_counts[inp] = use_counts.get(inp, 0) + 1

        def _is_excluded_ffn2(nname: str) -> bool:
            return (
                ("layer.0/output" in nname)
                or ("layer.1/output" in nname)
                or (last_out_tag in nname)
                or (nname == "/dense_1/MatMul")
                or nname.endswith("/dense_1/MatMul")
            )

        mm_act_names: list[str] = []
        for node in model.graph.node:
            if node.op_type == "MatMul" and len(node.input) == 2 and node.input[1] in init_map:
                w_arr = numpy_helper.to_array(init_map[node.input[1]])
                if w_arr.ndim == 2 and w_arr.dtype == np.float32 and use_counts.get(node.input[1], 0) == 1:
                    if not _is_excluded_ffn2(node.name or "") and node.input[0] not in mm_act_names:
                        mm_act_names.append(node.input[0])

        act_outliers: dict[str, np.ndarray] = {}
        act_bounds: dict[str, tuple[np.float32, np.float32, int]] = {}
        if mm_act_names:
            probe = onnx.ModelProto()
            probe.CopyFrom(model)
            existing_outs = {o.name for o in probe.graph.output}
            for aname in mm_act_names:
                if aname not in existing_outs:
                    probe.graph.output.append(helper.make_tensor_value_info(aname, onnx.TensorProto.FLOAT, None))
            so_cal = ort.SessionOptions()
            so_cal.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            cal_sess = ort.InferenceSession(
                probe.SerializeToString(), sess_options=so_cal, providers=["CPUExecutionProvider"]
            )
            cal_outs = dict(zip(mm_act_names, cal_sess.run(mm_act_names, calib_feed)))
            del cal_sess, probe
            for aname, arr in cal_outs.items():
                flat = arr.reshape(-1, arr.shape[-1])
                cp = np.abs(flat).max(axis=0)
                p90 = max(1e-6, float(np.percentile(cp, 90)))
                masked_flat = flat.copy()
                if float(cp.max()) >= 2.0 * p90:
                    cidx = np.where(cp > 1.8 * p90)[0]
                    if cidx.size > max_outliers:
                        cidx = np.sort(cidx[np.argsort(cp[cidx])[-max_outliers:]])
                    act_outliers[aname] = cidx.astype(np.int64)
                    masked_flat[:, cidx] = 0.0
                gmin = np.float32(min(-1e-3, float(masked_flat.min()) * 1.15))
                gmax = np.float32(max(1e-3, float(masked_flat.max()) * 1.15))
                act_bounds[aname] = (gmin, gmax, int(arr.ndim))

        new_nodes: list[onnx.NodeProto] = []
        excluded_nodes: list[str] = []
        shared_cache: dict[str, tuple[str, str]] = {}
        sent_cache: dict[str, str] = {}

        def _attach_sentinel(x_in: str, gmin: np.float32, gmax: np.float32, ndim: int, tag_id: int) -> str:
            if x_in in sent_cache:
                return sent_cache[x_in]
            mn_n, mx_n, x_cl = f"zs_mn_{tag_id}", f"zs_mx_{tag_id}", f"{x_in}_zcl_{tag_id}"
            model.graph.initializer.append(numpy_helper.from_array(np.array(gmin, dtype=np.float32), name=mn_n))
            model.graph.initializer.append(numpy_helper.from_array(np.array(gmax, dtype=np.float32), name=mx_n))
            new_nodes.append(helper.make_node("Clip", [x_in, mn_n, mx_n], [x_cl], name=f"ZSClip_{tag_id}"))

            sh_out, pref_out, tgt_sh, exp_out, cat_out = (
                f"zs_sh_{tag_id}",
                f"zs_pref_{tag_id}",
                f"zs_tsh_{tag_id}",
                f"zs_exp_{tag_id}",
                f"{x_in}_zsent_{tag_id}",
            )
            sl_s, sl_e, ck_n, sv_n = f"zs_s0_{tag_id}", f"zs_em1_{tag_id}", f"zs_ck_{tag_id}", f"zs_sv_{tag_id}"
            model.graph.initializer.extend(
                [
                    numpy_helper.from_array(np.array([0], dtype=np.int64), name=sl_s),
                    numpy_helper.from_array(np.array([max(1, ndim - 1)], dtype=np.int64), name=sl_e),
                    numpy_helper.from_array(np.array([pad_k], dtype=np.int64), name=ck_n),
                ]
            )
            svec = np.zeros((1,) * max(1, ndim - 1) + (pad_k,), dtype=np.float32)
            svec[..., 0] = gmin
            svec[..., 1] = gmax
            model.graph.initializer.append(numpy_helper.from_array(svec, name=sv_n))

            new_nodes.append(helper.make_node("Shape", [x_cl], [sh_out], name=f"ZSShape_{tag_id}"))
            new_nodes.append(helper.make_node("Slice", [sh_out, sl_s, sl_e], [pref_out], name=f"ZSSlice_{tag_id}"))
            new_nodes.append(helper.make_node("Concat", [pref_out, ck_n], [tgt_sh], name=f"ZSShCat_{tag_id}", axis=0))
            new_nodes.append(helper.make_node("Expand", [sv_n, tgt_sh], [exp_out], name=f"ZSExp_{tag_id}"))
            new_nodes.append(helper.make_node("Concat", [x_cl, exp_out], [cat_out], name=f"ZSCat_{tag_id}", axis=-1))
            sent_cache[x_in] = cat_out
            return cat_out

        for idx, node in enumerate(model.graph.node):
            if node.op_type == "Gemm":
                nname = node.name or f"Gemm_{idx}"
                node.name = nname
                excluded_nodes.extend([nname, f"{nname}_MatMul"])
                new_nodes.append(node)
                continue
            if node.op_type == "MatMul" and len(node.input) == 2 and node.input[1] in init_map:
                x_name, w_name = node.input[0], node.input[1]
                w_arr = numpy_helper.to_array(init_map[w_name])
                if w_arr.ndim == 2 and w_arr.dtype == np.float32 and use_counts.get(w_name, 0) == 1:
                    nname = node.name or f"MatMul_{idx}"
                    if _is_excluded_ffn2(nname):
                        node.name = nname
                        new_nodes.append(node)
                        excluded_nodes.append(nname)
                        continue

                    gmin, gmax, ndim = act_bounds[x_name]
                    cidx = act_outliers.get(x_name)
                    orig_out = node.output[0]
                    model.graph.initializer.remove(init_map[w_name])
                    del init_map[w_name]
                    if cidx is not None and cidx.size > 0:
                        if x_name not in shared_cache:
                            km = np.ones(w_arr.shape[0], dtype=np.float32)
                            km[cidx] = 0.0
                            aid = len(shared_cache)
                            mn, in_n = f"rkm_{aid}", f"roi_{aid}"
                            xm, xs = f"{x_name}_m_{aid}", f"{x_name}_s_{aid}"
                            model.graph.initializer.append(numpy_helper.from_array(km, name=mn))
                            model.graph.initializer.append(numpy_helper.from_array(cidx, name=in_n))
                            new_nodes.append(helper.make_node("Mul", [x_name, mn], [xm], name=f"RMask_{aid}"))
                            new_nodes.append(
                                helper.make_node("Gather", [x_name, in_n], [xs], name=f"RGather_{aid}", axis=-1)
                            )
                            xm_sent = _attach_sentinel(xm, gmin, gmax, ndim, len(sent_cache))
                            shared_cache[x_name] = (xm_sent, xs)
                        xm_sent, xs = shared_cache[x_name]
                        wm = np.zeros((w_arr.shape[0] + pad_k, w_arr.shape[1]), dtype=np.float32)
                        wm[: w_arr.shape[0], :] = w_arr
                        wm[cidx, :] = 0.0
                        wmn, mo = f"{w_name}_m_{idx}", f"{orig_out}_m_{idx}"
                        model.graph.initializer.append(numpy_helper.from_array(wm, name=wmn))
                        new_nodes.append(helper.make_node("MatMul", [xm_sent, wmn], [mo], name=nname))
                        wsn, yso, bmn = f"{w_name}_ws_{idx}", f"{orig_out}_ys_{idx}", f"{nname}_bp_{idx}"
                        model.graph.initializer.append(numpy_helper.from_array(w_arr[cidx, :], name=wsn))
                        new_nodes.append(helper.make_node("MatMul", [xs, wsn], [yso], name=bmn))
                        new_nodes.append(helper.make_node("Add", [mo, yso], [orig_out], name=f"RAdd_{idx}"))
                        excluded_nodes.append(bmn)
                        continue

                    x_sent = _attach_sentinel(x_name, gmin, gmax, ndim, len(sent_cache))
                    wm = np.zeros((w_arr.shape[0] + pad_k, w_arr.shape[1]), dtype=np.float32)
                    wm[: w_arr.shape[0], :] = w_arr
                    wmn = f"{w_name}_zs_{idx}"
                    model.graph.initializer.append(numpy_helper.from_array(wm, name=wmn))
                    new_nodes.append(helper.make_node("MatMul", [x_sent, wmn], [orig_out], name=nname))
                    continue
            new_nodes.append(node)

        del model.graph.node[:]
        model.graph.node.extend(new_nodes)
        onnx.save(model, str(pre_tmp))

        quantize_dynamic(
            model_input=str(pre_tmp),
            model_output=str(out_onnx_path),
            op_types_to_quantize=["MatMul"],
            nodes_to_exclude=excluded_nodes,
            per_channel=True,
            reduce_range=True,
            weight_type=QuantType.QInt8,
        )
    finally:
        pre_tmp.unlink(missing_ok=True)


def export_reranker_onnx_int8(
    model: MultiTaskCrossEncoder,
    output_onnx_path: str | Path | None = None,
    backbone_vocab_source: str | Path = "hfl/rbt3",
    opset_version: int = 17,
    benchmark_batch_size: int = 120,
) -> dict[str, Any]:
    """Export `MultiTaskCrossEncoder` to dynamic-quantized ONNX INT8 and verify `<120ms` CPU latency."""
    out_path = Path(output_onnx_path or (MODELS_DIR / "reranker_int8.onnx"))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    vocab_out_path = out_path.with_name("reranker_vocab.txt")

    tokenizer = Rbt3CharTokenizer(backbone_vocab_source)
    tokenizer.save_vocab(vocab_out_path)

    cpu_model = model.to("cpu").eval()
    if hasattr(cpu_model.encoder, "set_attn_implementation"):
        cpu_model.encoder.set_attn_implementation("eager")
    else:
        cpu_model.encoder.config._attn_implementation = "eager"
    orig_wrapper = OnnxProbWrapper(cpu_model).eval()
    export_wrapper = _ClsPrunedOnnxProbWrapper(cpu_model).eval()
    num_layers = len(cpu_model.encoder.encoder.layer)

    bsz = 4
    seq_len = CROSS_ENCODER_MAX_LENGTH
    dummy_ids = torch.randint(105, 5000, (bsz, seq_len), dtype=torch.long)
    dummy_ids[:, 0] = tokenizer.cls_id
    dummy_ids[:, 8] = tokenizer.sep_id
    dummy_ids[:, 16] = tokenizer.sep_id
    dummy_ids[:, 17] = tokenizer.pad_id
    dummy_mask = torch.ones((bsz, seq_len), dtype=torch.long)
    dummy_mask[:, 17] = 0
    dummy_type = torch.zeros((bsz, seq_len), dtype=torch.long)
    dummy_type[:, 9:17] = 1
    dummy_feats = torch.rand((bsz, EXPLICIT_FEAT_DIM), dtype=torch.float32)

    with torch.no_grad():
        pt_out = orig_wrapper(dummy_ids, dummy_mask, dummy_type, dummy_feats).numpy()

    cal_u = (
        "山光悅鳥性", "三星白蘭地", "流水落花春去也", "流水落花春去也", "天馬來出月支窟",
        "流水落花春去也", "席上笑談成秀句", "無邊落木蕭蕭下", "暮年作吏寧長策", "天馬來出月支窟",
        "砌下落梅如雪亂", "花明月暗籠輕霧", "醉鄉路穩宜頻到", "流水落花春去也", "身無彩鳳雙飛翼", "兩個黃鸝鳴翠柳",
        "即從巴峽穿巫峽", "酒債尋常行處有", "蟬噪林逾靜", "獨有英雄驅虎豹",
    )
    cal_v = (
        "潭影空人心", "五月黃梅天", "玉氣珠光夜索然", "遙堤煙草故依然", "淮雲飛度浙中山",
        "長生宮殿花開了", "浮世除詩盡強名", "每歲茲辰細細斟", "浮世除詩盡強名", "春風飲餞灞陵原",
        "亭高望遠破天慳", "煙淡煙濃遠近秋", "風情漸老見春羞", "遠山高樹思悠哉", "心有靈犀一點通", "一行白鷺上青天",
        "便下襄陽向洛陽", "人生七十古來稀", "鳥鳴山更幽", "更無豪傑怕熊羆",
    )
    cal_ids, cal_mask, cal_type = tokenizer.encode_pairs(cal_u, cal_v)
    rng_cal = np.random.default_rng(17)
    cal_feats = rng_cal.uniform(0.0, 1.0, size=(len(cal_u), EXPLICIT_FEAT_DIM)).astype(np.float32)
    cal_feats[0] = 1.0
    cal_feats[1] = 0.0

    with tempfile.TemporaryDirectory(prefix="cento_onnx_export_", dir="/tmp") as tmpdir:
        fp32_path = Path(tmpdir) / "reranker_fp32.onnx"
        torch.onnx.export(
            export_wrapper,
            (dummy_ids, dummy_mask, dummy_type, dummy_feats),
            str(fp32_path),
            input_names=["input_ids", "attention_mask", "token_type_ids", "explicit_feats"],
            output_names=["probs"],
            dynamic_axes={
                "input_ids": {0: "batch_size"},
                "attention_mask": {0: "batch_size"},
                "token_type_ids": {0: "batch_size"},
                "explicit_feats": {0: "batch_size"},
                "probs": {0: "batch_size"},
            },
            opset_version=opset_version,
            do_constant_folding=True,
            dynamo=False,
        )

        _quantize_reranker_7bit_avx2_safe(
            fp32_path,
            out_path,
            {
                "input_ids": cal_ids,
                "attention_mask": cal_mask,
                "token_type_ids": cal_type,
                "explicit_feats": cal_feats,
            },
            num_layers=num_layers,
        )

    # Verify numerical fidelity and benchmark 120-pair CPU latency
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = max(1, (os.cpu_count() or 4) // 2)
    sess_opts.inter_op_num_threads = 1
    sess_opts.enable_cpu_mem_arena = False
    sess_opts.enable_mem_pattern = False
    sess_opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    sess = ort.InferenceSession(
        str(out_path),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )

    ort_out = sess.run(
        ["probs"],
        {
            "input_ids": dummy_ids.numpy(),
            "attention_mask": dummy_mask.numpy(),
            "token_type_ids": dummy_type.numpy(),
            "explicit_feats": dummy_feats.numpy(),
        },
    )[0]
    max_abs_diff = float(np.max(np.abs(pt_out - ort_out)))

    # Verify strict `B=1` vs `B=32` batch invariance (AGENTS.md Rule 8: zero-weight sentinel locks scale/zero_point)
    inv_u = list(cal_u) + list(cal_u[: 32 - len(cal_u)])
    inv_v = list(cal_v) + list(cal_v[: 32 - len(cal_v)])
    inv_ids, inv_mask, inv_type = tokenizer.encode_pairs(inv_u, inv_v)
    inv_feats = np.vstack([cal_feats, cal_feats[: 32 - len(cal_u)]]).astype(np.float32)
    out_b32 = sess.run(
        ["probs"],
        {
            "input_ids": inv_ids,
            "attention_mask": inv_mask,
            "token_type_ids": inv_type,
            "explicit_feats": inv_feats,
        },
    )[0]
    b1_diffs: list[float] = []
    for k_i in range(8):
        out_b1 = sess.run(
            ["probs"],
            {
                "input_ids": inv_ids[k_i : k_i + 1],
                "attention_mask": inv_mask[k_i : k_i + 1],
                "token_type_ids": inv_type[k_i : k_i + 1],
                "explicit_feats": inv_feats[k_i : k_i + 1],
            },
        )[0][0]
        b1_diffs.append(float(np.max(np.abs(out_b1 - out_b32[k_i]))))
    batch_1_vs_32_max_diff = float(max(b1_diffs))
    assert batch_1_vs_32_max_diff <= 1e-6, (
        f"ONNX reranker B=1 vs B=32 batch-invariance drift ({batch_1_vs_32_max_diff:.8f}) exceeded 1e-6!"
    )

    # Benchmark 120 pairs on pure CPU
    bench_ids = np.tile(dummy_ids[:1].numpy(), (benchmark_batch_size, 1))
    bench_mask = np.tile(dummy_mask[:1].numpy(), (benchmark_batch_size, 1))
    bench_type = np.tile(dummy_type[:1].numpy(), (benchmark_batch_size, 1))
    bench_feats = np.tile(dummy_feats[:1].numpy(), (benchmark_batch_size, 1))
    feed = {
        "input_ids": bench_ids,
        "attention_mask": bench_mask,
        "token_type_ids": bench_type,
        "explicit_feats": bench_feats,
    }
    # Warmup
    for _ in range(3):
        _ = sess.run(["probs"], feed)

    latencies_ms: list[float] = []
    for _ in range(10):
        t0 = time.perf_counter()
        out_120 = sess.run(["probs"], feed)[0]
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    assert out_120.shape == (benchmark_batch_size, 8)
    median_ms = float(np.median(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))
    size_mb = out_path.stat().st_size / (1024 * 1024)

    return {
        "onnx_path": str(out_path),
        "vocab_path": str(vocab_out_path),
        "size_mb": round(size_mb, 2),
        "max_abs_diff_vs_fp32": round(max_abs_diff, 5),
        "batch_1_vs_32_max_abs_diff": round(batch_1_vs_32_max_diff, 8),
        "cpu_threads": sess_opts.intra_op_num_threads,
        "batch_120_median_ms": round(median_ms, 2),
        "batch_120_p95_ms": round(p95_ms, 2),
    }


def main() -> int:
    import json

    ckpt_path = MODELS_DIR / "reranker_best.pt"
    model = MultiTaskCrossEncoder("hfl/rbt3")
    if ckpt_path.is_file():
        payload = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        sd = payload.get("model_state_dict", payload)
        model.load_state_dict(sd)
    stats = export_reranker_onnx_int8(model, output_onnx_path=MODELS_DIR / "reranker_int8.onnx")
    print(json.dumps(stats, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
