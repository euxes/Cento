"""Unit and gate verification tests for M5 Multi-Task Cross-Encoder Reranker & ONNX INT8 Export (Stage S5)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pytest
import torch

from cento.constants import CROSS_ENCODER_MAX_LENGTH, DATASETS_DIR, MODELS_DIR
from cento.rerank.export_onnx import export_reranker_onnx_int8
from cento.rerank.features import (
    EXPLICIT_FEAT_DIM,
    Rbt3CharTokenizer,
    build_explicit_features_batch,
    is_valid_intra_topo_pair,
    order_query_candidate_slots,
)
from cento.rerank.infer import RERANK_OUTPUT_KEYS, OnnxReranker
from cento.rerank.model import MultiTaskCrossEncoder, compute_multitask_grouped_loss


def test_iron_slot_order_and_max_length_18() -> None:
    """§5.3 IRON RULE: Input MUST ALWAYS be `[CLS] 上联(仄尾) [SEP] 下联(平尾) [SEP]` with `max_length=18`.

    Whenever `q_prof.inferred_role == "down"` (Ping-tail lower line), `cand` MUST occupy slot 1
    and `q` MUST occupy slot 2!
    """
    tok = Rbt3CharTokenizer("hfl/rbt3")
    assert tok.max_length == 18 == CROSS_ENCODER_MAX_LENGTH

    # Case 1: Query is Ping-tail (`inferred_role == "down"`), e.g. `"中巴之東巴東山"` seeking Ze-tail upper line
    q_down = {"norm_text": "中巴之東巴東山", "inferred_role": "down", "length": 7}
    cand_up = {"norm_text": "北闕之南闕南路", "inferred_role": "up", "length": 7}

    up_items, down_items, swapped = order_query_candidate_slots(q_down, [cand_up])
    assert swapped is True
    assert up_items[0]["norm_text"] == "北闕之南闕南路"
    assert down_items[0]["norm_text"] == "中巴之東巴東山"

    ids, mask, ttype = tok.encode_pairs([up_items[0]["norm_text"]], [down_items[0]["norm_text"]])
    assert ids.shape == (1, 18)
    assert mask.shape == (1, 18)
    assert ttype.shape == (1, 18)
    # `[CLS]=101`, pos 8 `[SEP]=102`, pos 16 `[SEP]=102`, pos 17 `[PAD]=0`
    assert int(ids[0, 0]) == tok.cls_id
    assert int(ids[0, 8]) == tok.sep_id
    assert int(ids[0, 16]) == tok.sep_id
    assert int(ids[0, 17]) == tok.pad_id
    # Verify slot 1 contains `cand_up` characters and slot 2 contains `q_down` characters!
    assert int(ids[0, 1]) == tok.vocab["北"]
    assert int(ids[0, 9]) == tok.vocab["中"]
    assert list(ttype[0]) == [0] * 9 + [1] * 8 + [0]

    # Case 2: Query is Ze-tail (`inferred_role == "up"`), e.g. `"天馬來出月支窟"` seeking Ping-tail lower line
    q_up = {"norm_text": "天馬來出月支窟", "inferred_role": "up", "length": 7}
    cand_dn = {"norm_text": "春風飲餞灞陵原", "inferred_role": "down", "length": 7}
    up2, dn2, swapped2 = order_query_candidate_slots(q_up, [cand_dn])
    assert swapped2 is False
    assert up2[0]["norm_text"] == "天馬來出月支窟"
    assert dn2[0]["norm_text"] == "春風飲餞灞陵原"


def test_18dim_explicit_features_and_intra_topology() -> None:
    """§1.2 Rule 3 & §5.3: Verify 18-dim alignment feature vector and intra-line topology vs collision."""
    # `即從巴峽穿巫峽 / 便下襄陽向洛陽`: pos (3,6) repeat `峽` in up and `陽` in down (`峽 != 陽`) -> valid!
    assert is_valid_intra_topo_pair("即從巴峽穿巫峽", "便下襄陽向洛陽") is True
    # `中巴之東巴東山` double-loop (1,4) & (3,5) matched with distinct repeated chars -> valid!
    assert is_valid_intra_topo_pair("古塞之西塞西路", "中巴之東巴東山") is True
    # Same repeated Hanzi across lines (`巴峽穿巫峽` vs `三峽過巫峽` where `峽 == 峽`) -> NOT valid!
    assert is_valid_intra_topo_pair("即從巴峽穿巫峽", "便過三峽向巫峽") is False
    # All distinct chars -> NOT intra-line repetition topology!
    assert is_valid_intra_topo_pair("山光悅鳥性", "潭影空人心") is False

    u_p = {
        "norm_text": "身無彩鳳雙飛翼",
        "length": 7,
        "coarse_upos": [0, 2, 3, 0, 5, 2, 0],
        "sem_masks": [256, 32768, 2048, 16, 1024, 32768, 16],
        "rhythm_id": 2,
        "intra_topo_id": 0,
        "neg_flag": 1,
    }
    d_p = {
        "norm_text": "心有靈犀一點通",
        "length": 7,
        "coarse_upos": [0, 2, 3, 0, 5, 0, 2],
        "sem_masks": [256, 32768, 16384, 16, 1024, 1024, 32768],
        "rhythm_id": 2,
        "intra_topo_id": 0,
        "neg_flag": 0,
    }
    feats = build_explicit_features_batch([u_p], [d_p], ccpoem_cos=[0.64])
    assert feats.shape == (1, EXPLICIT_FEAT_DIM) == (1, 18)
    assert feats[0, 14] == 1.0  # rhythm match
    assert feats[0, 15] == 0.0  # no intra-topo repetition
    assert feats[0, 16] == 1.0  # negation polarity flip (`無` vs `有`)
    assert pytest.approx(float(feats[0, 17]), abs=1e-5) == 0.64


def test_multitask_loss_and_onnx_reranker_error_paths(tmp_path: Path) -> None:
    """Verify multi-task grouped loss backward pass, ONNX INT8 export, slot swap runtime, and error closure."""
    with pytest.raises(FileNotFoundError):
        OnnxReranker(tmp_path / "nonexistent.onnx")

    model = MultiTaskCrossEncoder("hfl/rbt3")
    ids = torch.randint(105, 2000, (4, 18), dtype=torch.long)
    mask = torch.ones((4, 18), dtype=torch.long)
    ttype = torch.zeros((4, 18), dtype=torch.long)
    exp = torch.rand((4, 18), dtype=torch.float32)

    s_pred, d_log, y_log = model(ids, mask, ttype, exp)
    assert s_pred.shape == (4, 2)
    assert d_log.shape == (4, 3)
    assert y_log.shape == (4, 3)

    loss, metrics = compute_multitask_grouped_loss(
        s_pred,
        d_log,
        y_log,
        struct_target=torch.tensor([[0.95, 0.90], [0.85, 0.80], [0.20, 0.10], [0.15, 0.08]]),
        defect_target=torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]),
        style_target=torch.zeros((4, 3)),
        sample_weights=torch.ones(4),
        group_indices=torch.tensor([[0, 1, 2, 3]], dtype=torch.long),
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert metrics["loss_total"] > 0.0

    # Export temporary ONNX INT8 and verify runtime slot reversal & `<120ms` 120-pair CPU inference
    onnx_file = tmp_path / "reranker_int8.onnx"
    export_stats = export_reranker_onnx_int8(model, output_onnx_path=onnx_file)
    assert onnx_file.is_file()
    assert export_stats["batch_120_median_ms"] < 120.0

    reranker = OnnxReranker(onnx_file)
    assert reranker.score_pairs({"norm_text": "山光悅鳥性", "inferred_role": "up"}, []) == []

    # Runtime verification of Ping-tail query (`"春風飲餞灞陵原"`, `inferred_role="down"`)
    q_ping = {"norm_text": "春風飲餞灞陵原", "inferred_role": "down", "length": 7}
    c_ze = {"norm_text": "天馬來出月支窟", "inferred_role": "up", "length": 7}
    prep = reranker.prepare_pair_tensors(q_ping, [c_ze], ccpoem_cos=[0.58])
    assert prep["swapped"] is True
    assert prep["up_texts"] == ["天馬來出月支窟"]
    assert prep["down_texts"] == ["春風飲餞灞陵原"]
    assert prep["input_ids"].shape == (1, 18)

    res_1 = reranker.score_pairs(q_ping, [c_ze], ccpoem_cos=[0.58])
    assert len(res_1) == 1
    assert tuple(res_1[0].keys()) == RERANK_OUTPUT_KEYS
    for v in res_1[0].values():
        assert 0.0 <= v <= 1.0


def test_production_onnx_model_and_s5_gates_when_trained() -> None:
    """Verify trained `data/models/reranker_int8.onnx` latency (`<120ms` for 120 pairs), exact vocab parity, and S5 gates."""
    prod_onnx = MODELS_DIR / "reranker_int8.onnx"
    vocab_txt = MODELS_DIR / "reranker_vocab.txt"
    rep_file = DATASETS_DIR / "m5_training_report.json"
    if not prod_onnx.is_file() or not rep_file.is_file():
        return

    # Regression guard for U+2028 line-separator preservation in `reranker_vocab.txt` (#47)
    assert vocab_txt.is_file()
    assert Rbt3CharTokenizer(vocab_txt).vocab == Rbt3CharTokenizer("hfl/rbt3").vocab

    report = json.loads(rep_file.read_text(encoding="utf-8"))
    tm = report["test_metrics"]
    assert tm["ndcg20_wt0"] > tm["baseline_ndcg20"]
    assert tm["bootstrap_p_value"] < 0.01
    assert tm["hezhang_false_kill_rate"] <= 0.02

    reranker = OnnxReranker(prod_onnx)
    q_prof = {
        "norm_text": "天馬來出月支窟",
        "inferred_role": "up",
        "length": 7,
        "coarse_upos": [0, 0, 2, 2, 0, 0, 1],
        "sem_masks": [1, 16, 32768, 32768, 5, 33280, 8194],
        "rhythm_id": 15,
    }
    cand_prof = {
        "norm_text": "春風飲餞灞陵原",
        "inferred_role": "down",
        "length": 7,
        "coarse_upos": [0, 0, 2, 2, 1, 1, 1],
        "sem_masks": [4, 513, 32768, 32768, 8194, 8194, 8194],
        "rhythm_id": 15,
    }
    cands_120 = [cand_prof for _ in range(120)]
    cos_120 = [0.60] * 120

    # Warmup + verify anchor fidelity (#47) + measure median of 5 runs for 120 pairs on pure CPU
    first_out = reranker.score_pairs(q_prof, cands_120, ccpoem_cos=[0.16] * 120)
    assert first_out[0]["s_syn"] >= 0.80
    assert first_out[0]["s_sem"] >= 0.72

    shanguang_out = reranker.score_couplet(
        {
            "norm_text": "山光悅鳥性",
            "inferred_role": "up",
            "length": 5,
            "coarse_upos": [0, 0, 2, 0, 0],
            "sem_masks": [2, 3072, 49152, 16, 16384],
            "rhythm_id": 1,
        },
        {
            "norm_text": "潭影空人心",
            "inferred_role": "down",
            "length": 5,
            "coarse_upos": [0, 0, 2, 0, 0],
            "sem_masks": [2, 2560, 32768, 256, 16640],
            "rhythm_id": 1,
        },
        ccpoem_cos=0.55,
    )
    assert shanguang_out["s_syn"] >= 0.90
    assert shanguang_out["s_sem"] >= 0.88
    times_ms = []
    for _ in range(5):
        t0 = time.perf_counter()
        outs = reranker.score_pairs(q_prof, cands_120, ccpoem_cos=cos_120)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    assert len(outs) == 120
    assert float(np.median(times_ms)) < 120.0
