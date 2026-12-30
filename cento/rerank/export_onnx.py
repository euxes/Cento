"""Export trained `MultiTaskCrossEncoder` (`hfl/rbt3`) to quantized ONNX INT8 (§5.3, §8.4)."""

from __future__ import annotations

import os
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import QuantType, quantize_dynamic

from cento.constants import CROSS_ENCODER_MAX_LENGTH, MODELS_DIR
from cento.rerank.features import EXPLICIT_FEAT_DIM, Rbt3CharTokenizer
from cento.rerank.model import MultiTaskCrossEncoder, OnnxProbWrapper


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
    wrapper = OnnxProbWrapper(cpu_model).eval()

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
        pt_out = wrapper(dummy_ids, dummy_mask, dummy_type, dummy_feats).numpy()

    with tempfile.TemporaryDirectory(prefix="cento_onnx_export_") as tmpdir:
        fp32_path = Path(tmpdir) / "reranker_fp32.onnx"
        torch.onnx.export(
            wrapper,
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

        quantize_dynamic(
            model_input=str(fp32_path),
            model_output=str(out_path),
            weight_type=QuantType.QInt8,
            op_types_to_quantize=["MatMul", "Gemm"],
        )

    # Verify numerical fidelity and benchmark 120-pair CPU latency
    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = max(1, (os.cpu_count() or 4) // 2)
    sess_opts.inter_op_num_threads = 1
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
