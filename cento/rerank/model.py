"""Multi-Task Cross-Encoder architecture (§5.3) built on `hfl/rbt3` (38M, Apache-2.0).

Late-fuses `[CLS]` representation (768d) with the 18d explicit alignment feature vector into 3 heads:
1. Structural Dual Regression Head -> `(s_syn, s_sem)` in `[0, 1]^2`
2. Multi-Label Semantic Defect Head -> `[p_hezhang, p_local_dup, p_pianku]` logits
3. Multi-Label Poetic Style Head   -> `[p_anti, p_flow, p_borrow]` logits
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoConfig, AutoModel

from cento.constants import FORBIDDEN_T2S_COLLAPSE_PAIRS
from cento.rerank.features import EXPLICIT_FEAT_DIM


@dataclass
class MultiTaskLossWeights:
    lambda_reg: float = 2.5
    lambda_rank: float = 2.0
    lambda_def: float = 1.0
    lambda_sty: float = 0.8
    margin_pos_mid: float = 0.22
    margin_pos_neg: float = 0.45
    margin_mid_neg: float = 0.15


def _warm_init_unambiguous_trad_embeddings(encoder: nn.Module, backbone_name_or_path: str) -> None:
    """Warm-initialize under-trained Traditional character slots in simplified-pretrained `hfl/rbt3`
    strictly for UNAMBIGUOUS 1-to-1 Traditional<->Simplified pairs (excluding all collapse pairs!).

    Runtime tokenization & ONNX inference remain 100% pure Canonical Traditional Chinese (`0` t2s).
    """
    try:
        from opencc import OpenCC
        from transformers import AutoTokenizer

        try:
            tok = AutoTokenizer.from_pretrained(str(backbone_name_or_path), local_files_only=True)
        except Exception:
            return
        vocab = tok.get_vocab()
        t2s = OpenCC("t2s")
        s2t = OpenCC("s2t")

        forbidden_chars: set[str] = set()
        for a, b in FORBIDDEN_T2S_COLLAPSE_PAIRS:
            forbidden_chars.add(a)
            forbidden_chars.add(b)

        # Build reverse map `simp -> list[trad]` across CJK vocab to strictly exclude 1-to-many collapses!
        simp_to_trads: dict[str, list[str]] = {}
        for token in vocab:
            if len(token) == 1 and "\u4e00" <= token <= "\u9fff" and token not in forbidden_chars:
                sc = t2s.convert(token)
                if len(sc) == 1 and sc != token and sc in vocab:
                    simp_to_trads.setdefault(sc, []).append(token)

        emb_weight = encoder.embeddings.word_embeddings.weight.data
        with torch.no_grad():
            for sc, trad_list in simp_to_trads.items():
                # Strictly 1-to-1 bijection check (zero ambiguous collapse!)
                if len(trad_list) == 1 and s2t.convert(sc) == trad_list[0]:
                    t_id = vocab[trad_list[0]]
                    s_id = vocab[sc]
                    emb_weight[t_id].copy_(0.85 * emb_weight[s_id] + 0.15 * emb_weight[t_id])
    except Exception:
        return


def _load_backbone_encoder(backbone_name_or_path: str, pretrained: bool = True) -> nn.Module:
    """Load `hfl/rbt3` (or compatible BERT encoder) cleanly across PyTorch 2.6+ legacy `.bin` files."""
    from pathlib import Path
    from huggingface_hub import hf_hub_download

    p = Path(backbone_name_or_path)
    local_only = True
    try:
        cfg = AutoConfig.from_pretrained(backbone_name_or_path, local_files_only=True)
    except Exception:
        local_only = False
        cfg = AutoConfig.from_pretrained(backbone_name_or_path)

    encoder = AutoModel.from_config(cfg)
    if not pretrained:
        return encoder

    # Try safetensors / standard from_pretrained first
    try:
        enc = AutoModel.from_pretrained(backbone_name_or_path, local_files_only=local_only)
        _warm_init_unambiguous_trad_embeddings(enc, backbone_name_or_path)
        return enc
    except Exception:
        pass

    # Fallback for pre-PyTorch-1.6 legacy `pytorch_model.bin` (such as `hfl/rbt3`)
    if p.is_dir() and (p / "pytorch_model.bin").is_file():
        bin_path = p / "pytorch_model.bin"
    else:
        bin_path = Path(
            hf_hub_download(
                repo_id=str(backbone_name_or_path),
                filename="pytorch_model.bin",
                local_files_only=local_only,
            )
        )

    raw_sd = torch.load(str(bin_path), map_location="cpu", weights_only=False)
    model_keys = set(encoder.state_dict().keys())
    cleaned_sd: dict[str, torch.Tensor] = {}
    for k, v in raw_sd.items():
        nk = k
        if nk.startswith("bert.") and nk[5:] in model_keys:
            nk = nk[5:]
        # Handle gamma/beta LayerNorm naming in vintage checkpoints
        nk = nk.replace(".gamma", ".weight").replace(".beta", ".bias")
        if nk.startswith("bert.") and nk[5:] in model_keys:
            nk = nk[5:]
        if nk in model_keys:
            cleaned_sd[nk] = v

    missing, _ = encoder.load_state_dict(cleaned_sd, strict=False)
    core_missing = [k for k in missing if not k.startswith("pooler.") and "position_ids" not in k]
    if core_missing:
        raise RuntimeError(f"Missing core encoder weights when loading {backbone_name_or_path}: {core_missing}")
    _warm_init_unambiguous_trad_embeddings(encoder, backbone_name_or_path)
    return encoder


class MultiTaskCrossEncoder(nn.Module):
    """`hfl/rbt3` Cross-Encoder + 18-dim explicit alignment late fusion."""

    def __init__(
        self,
        backbone_name_or_path: str = "hfl/rbt3",
        explicit_dim: int = EXPLICIT_FEAT_DIM,
        dropout: float = 0.15,
        pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.encoder = _load_backbone_encoder(backbone_name_or_path, pretrained=pretrained)

        hidden_size: int = int(self.encoder.config.hidden_size)
        fused_dim = hidden_size + explicit_dim

        self.feat_drop = nn.Dropout(dropout)
        self.feat_proj = nn.Sequential(
            nn.Linear(explicit_dim, 64),
            nn.GELU(),
            nn.LayerNorm(64),
        )
        # 64-dim bottleneck on 768d [CLS] prevents single-poem topical co-occurrence from drowning syntactic parallelism!
        self.cls_bottleneck = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Dropout(0.25),
            nn.Linear(hidden_size, 96),
            nn.GELU(),
        )
        # Dedicated topic-invariant structural MLP over dims 0..15 (7 UPOS + 7 classical sem + rhythm + intra-topo)
        self.pure_struct_mlp = nn.Sequential(
            nn.Linear(16, 48),
            nn.GELU(),
            nn.Linear(48, 2),
        )
        joint_dim = 96 + 64 + explicit_dim

        self.shared_trunk = nn.Sequential(
            nn.LayerNorm(joint_dim),
            nn.Dropout(dropout),
            nn.Linear(joint_dim, 192),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Head 1: (s_syn, s_sem) logits + explicit structural skip-connection -> sigmoid gives [0, 1]^2
        self.struct_head = nn.Linear(192, 2)
        # Head 2: [p_hezhang, p_local_dup, p_pianku] logits
        self.defect_head = nn.Linear(192, 3)
        # Head 3: [p_anti, p_flow, p_borrow] logits
        self.style_head = nn.Linear(192, 3)

    def forward_with_logits(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor,
        explicit_feats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(struct_scores [B,2], struct_logits [B,2], defect_logits [B,3], style_logits [B,3])`."""
        outputs = self.encoder(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        cls_raw = outputs.last_hidden_state[:, 0, :]
        cls_emb = self.cls_bottleneck(cls_raw)
        feat_emb = self.feat_proj(explicit_feats)
        joint = torch.cat([cls_emb, feat_emb, explicit_feats], dim=-1)
        hidden = self.shared_trunk(joint)

        struct_logits = self.struct_head(hidden) + self.pure_struct_mlp(explicit_feats[:, :16])
        struct_scores = torch.sigmoid(struct_logits)
        defect_logits = self.defect_head(hidden)
        style_logits = self.style_head(hidden)
        return struct_scores, struct_logits, defect_logits, style_logits

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor,
        explicit_feats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(struct_scores [B,2] in [0,1], defect_logits [B,3], style_logits [B,3])`."""
        struct_scores, _, defect_logits, style_logits = self.forward_with_logits(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            explicit_feats=explicit_feats,
        )
        return struct_scores, defect_logits, style_logits

    def predict_probs(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor,
        explicit_feats: torch.Tensor,
    ) -> torch.Tensor:
        """Return concatenated `[B, 8]` probabilities in `[0, 1]`:
        `[s_syn, s_sem, p_hezhang, p_local_dup, p_pianku, p_anti, p_flow, p_borrow]`.
        """
        struct_scores, defect_logits, style_logits = self.forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            explicit_feats=explicit_feats,
        )
        return torch.cat(
            [struct_scores, torch.sigmoid(defect_logits), torch.sigmoid(style_logits)],
            dim=-1,
        )


class OnnxProbWrapper(nn.Module):
    """Thin wrapper emitting `[B, 8]` probabilities directly for ONNX Runtime CPU inference."""

    def __init__(self, core_model: MultiTaskCrossEncoder) -> None:
        super().__init__()
        self.core_model = core_model

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        token_type_ids: torch.Tensor,
        explicit_feats: torch.Tensor,
    ) -> torch.Tensor:
        return self.core_model.predict_probs(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
            explicit_feats=explicit_feats,
        )


def compute_multitask_grouped_loss(
    struct_pred: torch.Tensor,
    defect_logits: torch.Tensor,
    style_logits: torch.Tensor,
    struct_target: torch.Tensor,
    defect_target: torch.Tensor,
    style_target: torch.Tensor,
    sample_weights: torch.Tensor,
    group_indices: torch.Tensor | None = None,
    weights: MultiTaskLossWeights | None = None,
    struct_logits: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute §5.3 joint multi-task loss:
    `L = L_reg(S_syn, S_sem) + lambda_rank * L_margin_group + lambda_def * L_BCE(def) + lambda_sty * L_BCE(sty)`

    Uses soft-target BCE-with-logits (when `struct_logits` is passed) + SmoothL1 so structural heads
    never suffer from sigmoid-saturation gradient vanishing against negative-majority batches!
    """
    w = weights or MultiTaskLossWeights()
    sw = sample_weights.clamp(min=0.05)
    sw_norm = sw / sw.mean().clamp(min=1e-6)

    # 1. Non-saturating soft-target BCE + Smooth L1 regression on (S_syn, S_sem)
    st_clamped = struct_target.clamp(0.01, 0.99)
    reg_l1 = F.smooth_l1_loss(struct_pred, st_clamped, reduction="none", beta=0.08).mean(dim=-1)
    if struct_logits is not None:
        reg_bce = F.binary_cross_entropy_with_logits(struct_logits, st_clamped, reduction="none").mean(dim=-1)
        reg_per_item = 0.75 * reg_bce + 0.25 * reg_l1
    else:
        reg_per_item = reg_l1
    loss_reg = (reg_per_item * sw_norm).mean()

    # 2. Multi-label BCE on semantic defects [hezhang, local_dup, pianku]
    # Strict false-kill protection (`<= 2%` redline!) on clean parallel & antithesis/flow/borrow couplets
    pos_weight_def = struct_pred.new_tensor([2.2, 2.5, 3.0])
    bce_def_mat = F.binary_cross_entropy_with_logits(
        defect_logits, defect_target, pos_weight=pos_weight_def, reduction="none"
    )
    non_hz = defect_target[:, 0] < 0.5
    style_protected = (style_target.sum(dim=-1) > 0.5) & non_hz
    clean_pos = (struct_target[:, 0] > 0.70) & non_hz
    hz_fp_guard = torch.where(
        style_protected,
        struct_pred.new_tensor(4.5),
        torch.where(clean_pos, struct_pred.new_tensor(2.0), struct_pred.new_tensor(1.0)),
    )
    bce_def_mat[:, 0] = bce_def_mat[:, 0] * hz_fp_guard
    loss_def = (bce_def_mat.mean(dim=-1) * sw_norm).mean()

    # 3. Multi-label BCE on styles [anti, flow, borrow]
    pos_weight_sty = struct_pred.new_tensor([7.0, 6.0, 6.0])
    bce_sty = F.binary_cross_entropy_with_logits(
        style_logits, style_target, pos_weight=pos_weight_sty, reduction="none"
    ).mean(dim=-1)
    loss_sty = (bce_sty * sw_norm).mean()

    # 4. Query-Grouped Pairwise MarginRankingLoss (§4.4, §5.3)
    # Effective quality utility: structural mean minus full-hezhang penalty
    hz_prob = torch.sigmoid(defect_logits[:, 0])
    eff_quality = 0.55 * struct_pred[:, 0] + 0.45 * struct_pred[:, 1] - 0.65 * hz_prob

    loss_rank = struct_pred.new_tensor(0.0)
    if group_indices is not None and group_indices.numel() > 0:
        idx_pos = group_indices[:, 0]
        idx_mid = group_indices[:, 1]
        idx_tone = group_indices[:, 2]
        idx_rand = group_indices[:, 3]

        q_pos = eff_quality[idx_pos]
        q_mid = eff_quality[idx_mid]
        q_tone = eff_quality[idx_tone]
        q_rand = eff_quality[idx_rand]

        ones = torch.ones_like(q_pos)
        # v+ > v_mid/hz, v+ > v_tone_misaligned, v+ > v_rand, and struct(v_pos) > struct(v_tone)
        s_mean = 0.55 * struct_pred[:, 0] + 0.45 * struct_pred[:, 1]
        r1 = F.margin_ranking_loss(q_pos, q_mid, ones, margin=w.margin_pos_mid)
        r2 = F.margin_ranking_loss(s_mean[idx_pos], s_mean[idx_tone], ones, margin=w.margin_pos_neg)
        r3 = F.margin_ranking_loss(s_mean[idx_pos], s_mean[idx_rand], ones, margin=w.margin_pos_neg)
        loss_rank = (r1 + r2 + r3) / 3.0

    total = (
        w.lambda_reg * loss_reg
        + w.lambda_rank * loss_rank
        + w.lambda_def * loss_def
        + w.lambda_sty * loss_sty
    )
    metrics = {
        "loss_total": float(total.detach().item()),
        "loss_reg": float(loss_reg.detach().item()),
        "loss_rank": float(loss_rank.detach().item()),
        "loss_def": float(loss_def.detach().item()),
        "loss_sty": float(loss_sty.detach().item()),
    }
    return total, metrics
