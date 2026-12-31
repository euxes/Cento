"""Online CPU ONNX Runtime INT8 Reranker (§5.3, §8.1).

Enforces the iron slot-ordering contract:
- Always encodes `[CLS] 上联(仄尾) [SEP] 下联(平尾) [SEP]` with `max_length = 18`.
- Whenever `q_prof.inferred_role == "down"` (Ping-tail query seeking Ze-tail upper line),
  `cand` is placed in slot 1 (upper line) and `q` is placed in slot 2 (lower line).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import onnxruntime as ort

from cento.constants import CROSS_ENCODER_MAX_LENGTH, MODELS_DIR
from cento.rerank.features import (
    EXPLICIT_FEAT_DIM,
    Rbt3CharTokenizer,
    build_explicit_features_batch,
    extract_line_view,
    order_query_candidate_slots,
)

RERANK_OUTPUT_KEYS: tuple[str, ...] = (
    "s_syn",
    "s_sem",
    "p_hezhang",
    "p_local_dup",
    "p_pianku",
    "p_anti",
    "p_flow",
    "p_borrow",
)


class OnnxReranker:
    """Thread-safe CPU ONNX INT8 Multi-Task Cross-Encoder Reranker."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        vocab_path: str | Path | None = None,
        intra_op_num_threads: int | None = None,
        warmup: bool = True,
    ) -> None:
        self.model_path = Path(model_path or (MODELS_DIR / "reranker_int8.onnx"))
        if not self.model_path.is_file():
            raise FileNotFoundError(f"ONNX reranker model not found: {self.model_path}")

        default_vocab = self.model_path.with_name("reranker_vocab.txt")
        v_source: str | Path = vocab_path or (default_vocab if default_vocab.is_file() else "hfl/rbt3")
        self.tokenizer = Rbt3CharTokenizer(v_source)
        self.max_length: int = CROSS_ENCODER_MAX_LENGTH

        threads = intra_op_num_threads if intra_op_num_threads is not None else max(1, (os.cpu_count() or 4) // 2)
        self.intra_op_num_threads: int = max(1, int(threads))

        sess_options = ort.SessionOptions()
        sess_options.intra_op_num_threads = self.intra_op_num_threads
        sess_options.inter_op_num_threads = 1
        sess_options.enable_cpu_mem_arena = False
        sess_options.enable_mem_pattern = False
        sess_options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        self.session = ort.InferenceSession(
            str(self.model_path),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )

        if warmup:
            self._warmup()

    def _warmup(self) -> None:
        ids, mask, ttype = self.tokenizer.encode_pairs(["山光悅鳥性"], ["潭影空人心"])
        feats = np.zeros((1, EXPLICIT_FEAT_DIM), dtype=np.float32)
        _ = self.session.run(
            ["probs"],
            {
                "input_ids": ids,
                "attention_mask": mask,
                "token_type_ids": ttype,
                "explicit_feats": feats,
            },
        )

    def prepare_pair_tensors(
        self,
        q_prof: Any,
        cand_profs: Sequence[Any],
        ccpoem_cos: Sequence[float] | np.ndarray | None = None,
    ) -> dict[str, Any]:
        """Prepare slot-ordered tensors (`[CLS] up(Ze) [SEP] down(Ping) [SEP]`, `max_length=18`).

        Exposed for direct audit & unit testing of slot order when `q_prof.inferred_role == 'down'`.
        """
        up_items, down_items, swapped = order_query_candidate_slots(q_prof, cand_profs)
        up_texts = [extract_line_view(item)["text"] for item in up_items]
        down_texts = [extract_line_view(item)["text"] for item in down_items]

        input_ids, attention_mask, token_type_ids = self.tokenizer.encode_pairs(up_texts, down_texts)
        explicit_feats = build_explicit_features_batch(up_items, down_items, ccpoem_cos=ccpoem_cos)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_type_ids": token_type_ids,
            "explicit_feats": explicit_feats,
            "up_texts": up_texts,
            "down_texts": down_texts,
            "swapped": swapped,
        }

    @staticmethod
    def _probs_to_dicts(probs: np.ndarray) -> list[dict[str, float]]:
        clipped = np.clip(probs, 0.0, 1.0)
        results: list[dict[str, float]] = []
        for row in clipped:
            results.append(
                {
                    "s_syn": float(row[0]),
                    "s_sem": float(row[1]),
                    "p_hezhang": float(row[2]),
                    "p_local_dup": float(row[3]),
                    "p_pianku": float(row[4]),
                    "p_anti": float(row[5]),
                    "p_flow": float(row[6]),
                    "p_borrow": float(row[7]),
                }
            )
        return results

    def score_pairs(
        self,
        q_prof: Any,
        cand_profs: Sequence[Any],
        ccpoem_cos: Sequence[float] | np.ndarray | None = None,
    ) -> list[dict[str, float]]:
        """Score a batch of recalled candidates against `q_prof`.

        Strictly enforces `[CLS] cand(Ze) [SEP] q(Ping) [SEP]` whenever `q_prof.inferred_role == 'down'`.
        """
        if not cand_profs:
            return []

        prepared = self.prepare_pair_tensors(q_prof, cand_profs, ccpoem_cos=ccpoem_cos)
        probs = self.session.run(
            ["probs"],
            {
                "input_ids": prepared["input_ids"],
                "attention_mask": prepared["attention_mask"],
                "token_type_ids": prepared["token_type_ids"],
                "explicit_feats": prepared["explicit_feats"],
            },
        )[0]
        return self._probs_to_dicts(probs)

    def score_ordered_batch(
        self,
        up_profs: Sequence[Any],
        down_profs: Sequence[Any],
        ccpoem_cos: Sequence[float] | np.ndarray | None = None,
    ) -> list[dict[str, float]]:
        """Score explicitly ordered `(up_profs, down_profs)` batches."""
        if not up_profs:
            return []
        if len(up_profs) != len(down_profs):
            raise ValueError("up_profs and down_profs must have equal length")

        up_texts = [extract_line_view(item)["text"] for item in up_profs]
        down_texts = [extract_line_view(item)["text"] for item in down_profs]
        input_ids, attention_mask, token_type_ids = self.tokenizer.encode_pairs(up_texts, down_texts)
        explicit_feats = build_explicit_features_batch(up_profs, down_profs, ccpoem_cos=ccpoem_cos)

        probs = self.session.run(
            ["probs"],
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "token_type_ids": token_type_ids,
                "explicit_feats": explicit_feats,
            },
        )[0]
        return self._probs_to_dicts(probs)

    def score_couplet(
        self,
        up_prof: Any,
        down_prof: Any,
        ccpoem_cos: float = 0.0,
    ) -> dict[str, float]:
        """Score a single explicit `(up_prof, down_prof)` couplet (e.g. for `/api/explain`)."""
        return self.score_ordered_batch([up_prof], [down_prof], ccpoem_cos=[ccpoem_cos])[0]
