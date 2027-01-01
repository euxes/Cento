"""Offline High-Throughput Apple M4 MPS Batch Corpus Profiler (`cento/profile/batch_build.py`).

Profiles all ~2.58M 5/7-char Canonical Traditional lines in `data/processed/corpus.sqlite`:
1. Refines dual-reading character Ping/Ze priors over regulated 8-line poems (§5.1.1) and locks
   unambiguous regulated even-line Ping rhyme tails to `1` (`can_P`) while keeping unresolved
   dual-reading tails as `3` (`0b11`) so they enter both `P` and `Z` buckets (§2.1, <8% redundancy).
2. Runs batch GPU UPOS inference on Apple Silicon MPS (`device="mps"`, `fp16`, length-grouped
   zero-padding batches without redundant attention-mask broadcast, deduplicating identical line
   strings so each unique verse is inferred once on GPU).
3. Saves contiguous `line_id`-aligned (`0..N-1`) arrays to BOTH `data/processed/profiles/corpus_profiles.npz`
   AND individual memory-mappable `.npy` files in `data/processed/profiles/`:
   - `tone_bits[N, 7] uint8` (`1=can_P, 2=can_Z, 3=both, 0=pad`)
   - `coarse_upos[N, 7] uint8` (`0..11`, padded with `11`)
   - `func_mask[N] uint8`
   - `neg_flag[N] uint8`
   - `rhythm_id[N] uint8`
   - `intra_topo_id[N] uint8`
   - `self_pair[N] uint8`
   - `sem_masks[N, 7] uint16`
   - `lengths[N] uint8`
   - `poem_ids[N] int32`
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sqlite3
import time
from typing import Any

import numpy as np
import torch
from transformers import AutoModelForTokenClassification

from cento.constants import (
    CORPUS_DB_PATH,
    EXTERNAL_DATA_DIR,
    MODELS_DIR,
    PROFILES_DIR,
    TONE_AMBIG,
    TONE_BIT_P,
    TONE_BIT_Z,
    TONE_TO_BITS,
)
from cento.profile.profiler import compute_intra_topo, detect_self_pair
from cento.profile.rhyme import DEFAULT_PINGSHUI_PATH, DEFAULT_PRIORS_PATH, PingshuiRhymeTable
from cento.profile.semantics import ClassicalSemantics
from cento.profile.upos import (
    DEFAULT_HF_UPOS_DIR,
    DEFAULT_META_PATH,
    DEFAULT_ONNX_PATH,
    decode_upos_sequence,
    export_upos_int8_onnx,
)


def _select_device(requested: str | None = None) -> str:
    if requested:
        return requested
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def _find_regulated_locked_tails(
    rows: list[tuple[int, int, int, int, int, int, str]],
    rhyme_table: PingshuiRhymeTable,
) -> tuple[set[int], set[int]]:
    """Identify `line_id`s of regulated 8-line tails uniquely disambiguated by poem rhyme & meter (§2.1, §5.1.1).

    - Even lines (indices 1, 3, 5, 7) matching the dominant Pingshui Ping rhyme -> locked to Ping (`1`).
    - Odd non-first lines (indices 2, 4, 6) NOT belonging to the dominant Ping rhyme -> locked to Ze (`2`).
    """
    locked_ping_line_ids: set[int] = set()
    locked_ze_line_ids: set[int] = set()
    n = len(rows)
    i = 0
    while i <= n - 8:
        r0 = rows[i]
        if r0[4] != 8 or rows[i + 7][1] != r0[1]:
            i += 1
            continue
        chunk = rows[i : i + 8]
        if not all(r[1] == r0[1] and r[4] == 8 and r[5] == r0[5] for r in chunk):
            i += 1
            continue
        chunk_sorted = sorted(chunk, key=lambda x: x[2] * 2 + x[3])
        if [r[2] * 2 + r[3] for r in chunk_sorted] != [0, 1, 2, 3, 4, 5, 6, 7]:
            i += 8
            continue
        i += 8

        rhy_cnt: Counter[str] = Counter()
        for idx_even in (1, 3, 5, 7):
            tail_ch = chunk_sorted[idx_even][6][-1]
            for rn in rhyme_table.char_ping_rhymes.get(tail_ch, ()):
                rhy_cnt[rn] += 1
        if not rhy_cnt or rhy_cnt.most_common(1)[0][1] < 3:
            continue
        dom_rhy = rhy_cnt.most_common(1)[0][0]
        for idx_even in (1, 3, 5, 7):
            lid = chunk_sorted[idx_even][0]
            tail_ch = chunk_sorted[idx_even][6][-1]
            if (
                rhyme_table.char_tone.get(tail_ch) == TONE_AMBIG
                and dom_rhy in rhyme_table.char_ping_rhymes.get(tail_ch, ())
            ):
                locked_ping_line_ids.add(lid)
        for idx_odd in (2, 4, 6):
            lid = chunk_sorted[idx_odd][0]
            tail_ch = chunk_sorted[idx_odd][6][-1]
            if (
                rhyme_table.char_tone.get(tail_ch) == TONE_AMBIG
                and dom_rhy not in rhyme_table.char_ping_rhymes.get(tail_ch, ())
            ):
                locked_ze_line_ids.add(lid)

    return locked_ping_line_ids, locked_ze_line_ids


def build_corpus_profiles(
    corpus_db_path: Path | str = CORPUS_DB_PATH,
    output_dir: Path | str = PROFILES_DIR,
    *,
    hf_model_dir: Path | str = DEFAULT_HF_UPOS_DIR,
    onnx_path: Path | str = DEFAULT_ONNX_PATH,
    meta_path: Path | str = DEFAULT_META_PATH,
    batch_size: int = 1024,
    device: str | None = None,
    cpu_assist: bool = True,
    limit: int | None = None,
) -> dict[str, Any]:
    """Run full-corpus Stage S2 profiling on Apple M4 MPS fp16 and write aligned contiguous arrays."""
    t_start = time.perf_counter()
    db_path = Path(corpus_db_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not Path(onnx_path).is_file() or not Path(meta_path).is_file():
        export_upos_int8_onnx(hf_model_dir=hf_model_dir, onnx_output_path=onnx_path, meta_output_path=meta_path)

    # 1. Load & refine Pingshui 106-rhyme table + dual-reading priors from regulated 8-line poems
    rhyme_table = PingshuiRhymeTable(
        wikitext_path=DEFAULT_PINGSHUI_PATH,
        priors_path=DEFAULT_PRIORS_PATH,
        corpus_db_path=db_path,
    )
    if not DEFAULT_PRIORS_PATH.is_file():
        rhyme_table.refine_priors_from_corpus(db_path, save_path=DEFAULT_PRIORS_PATH)

    semantics = ClassicalSemantics()

    # 2. Load contiguous lines from corpus.sqlite ordered strictly by line_id (0..N-1)
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        sql = (
            "SELECT line_id, poem_id, couplet_idx, side, total_lines, length, norm_text "
            "FROM lines ORDER BY line_id ASC"
        )
        if limit is not None:
            sql += f" LIMIT {int(limit)}"
        rows = conn.execute(sql).fetchall()
    finally:
        conn.close()

    N = len(rows)
    if N == 0:
        raise RuntimeError(f"No lines found in {db_path}")

    # Verify contiguous line_id alignment 0..N-1
    if rows[0][0] != 0 or rows[-1][0] != N - 1:
        raise RuntimeError(f"Non-contiguous line_id range in {db_path}: first={rows[0][0]}, last={rows[-1][0]}, N={N}")

    print(f"[M2 batch_build] Loaded {N:,} contiguous lines from {db_path.name} in {time.perf_counter()-t_start:.1f}s")

    # Find regulated 8-line even rhyme tails whose dual-reading tail is locked to Ping
    locked_ping_lids, locked_ze_lids = _find_regulated_locked_tails(rows, rhyme_table)
    print(
        f"[M2 batch_build] Locked regulated dual-reading tails: Ping={len(locked_ping_lids):,}, Ze={len(locked_ze_lids):,}"
    )

    # Allocate contiguous output arrays
    tone_bits = np.zeros((N, 7), dtype=np.uint8)
    coarse_upos = np.full((N, 7), 11, dtype=np.uint8)
    func_mask = np.zeros(N, dtype=np.uint8)
    neg_flag = np.zeros(N, dtype=np.uint8)
    rhythm_id = np.zeros(N, dtype=np.uint8)
    intra_topo_id = np.zeros(N, dtype=np.uint8)
    self_pair = np.zeros(N, dtype=np.uint8)
    sem_masks = np.zeros((N, 7), dtype=np.uint16)
    lengths = np.zeros(N, dtype=np.uint8)
    poem_ids = np.zeros(N, dtype=np.int32)

    # Deduplicate unique line texts by length (5 vs 7) so repeated lines across 300k poems are inferred once!
    unique_5: list[str] = []
    u5_to_idx: dict[str, int] = {}
    unique_7: list[str] = []
    u7_to_idx: dict[str, int] = {}

    line_u_idx = np.empty(N, dtype=np.int32)
    char_tbit_cache: dict[str, int] = {}

    for lid, pid, _cidx, _side, _tot, length, text in rows:
        lengths[lid] = length
        poem_ids[lid] = pid

        # Tone bits per character
        for pos, ch in enumerate(text):
            tb = char_tbit_cache.get(ch)
            if tb is None:
                tb = TONE_TO_BITS[rhyme_table.lookup_char_tone(ch)[0]]
                char_tbit_cache[ch] = tb
            tone_bits[lid, pos] = tb
        if lid in locked_ping_lids:
            tone_bits[lid, length - 1] = TONE_BIT_P
        elif lid in locked_ze_lids:
            tone_bits[lid, length - 1] = TONE_BIT_Z

        if length == 5:
            uidx = u5_to_idx.get(text)
            if uidx is None:
                uidx = len(unique_5)
                u5_to_idx[text] = uidx
                unique_5.append(text)
            line_u_idx[lid] = uidx
        else:
            uidx = u7_to_idx.get(text)
            if uidx is None:
                uidx = len(unique_7)
                u7_to_idx[text] = uidx
                unique_7.append(text)
            line_u_idx[lid] = uidx

    print(
        f"[M2 batch_build] Unique texts: 5-char={len(unique_5):,} (from {int((lengths==5).sum()):,}), "
        f"7-char={len(unique_7):,} (from {int((lengths==7).sum()):,})"
    )

    # 3. Load PyTorch UPOS model on Apple M4 MPS fp16 for zero-padding fixed-shape batch inference
    meta = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    vocab: dict[str, int] = {str(k): int(v) for k, v in meta["vocab"].items()}
    cls_id = int(meta["cls_token_id"])
    sep_id = int(meta["sep_token_id"])
    unk_id = int(meta["unk_token_id"])
    id2label: dict[int, str] = {int(k): str(v) for k, v in meta["id2label"].items()}

    dev = _select_device(device)
    src_dir = str(hf_model_dir) if Path(hf_model_dir).is_dir() else "KoichiYasuoka/roberta-classical-chinese-base-upos"
    model: Any | None = None

    def _get_model() -> Any:
        nonlocal model
        if model is None:
            model = AutoModelForTokenClassification.from_pretrained(src_dir)
            model.eval()
            if dev in ("mps", "cuda"):
                model.to(device=dev, dtype=torch.float16)
            else:
                model.to(device=dev)
        return model

    def _infer_unique_group(texts: list[str], L: int) -> np.ndarray:
        """Infer pred label IDs `[M, L]` (`uint8`) on M4 MPS fp16 (+ optional CPU AMX ONNX INT8 assist)."""
        import concurrent.futures
        import onnxruntime as ort

        M = len(texts)
        if M == 0:
            return np.zeros((0, L), dtype=np.uint8)

        t_enc = time.perf_counter()
        bmp_lut = np.full(65536, unk_id, dtype=np.int32)
        for ch_k, tok_id in vocab.items():
            if len(ch_k) == 1 and ord(ch_k) < 65536:
                bmp_lut[ord(ch_k)] = tok_id

        joined = "".join(texts)
        cps = np.frombuffer(joined.encode("utf-32-le"), dtype=np.uint32).reshape(M, L)
        ids_np = np.empty((M, L + 2), dtype=np.int64)
        ids_np[:, 0] = cls_id
        ids_np[:, L + 1] = sep_id
        bmp_mask = cps < 65536
        if bmp_mask.all():
            ids_np[:, 1 : L + 1] = bmp_lut[cps]
        else:
            safe_cps = np.where(bmp_mask, cps, 0)
            mapped = bmp_lut[safe_cps]
            non_bmp_rows, non_bmp_cols = np.where(~bmp_mask)
            for r_i, c_i in zip(non_bmp_rows.tolist(), non_bmp_cols.tolist()):
                mapped[r_i, c_i] = vocab.get(texts[r_i][c_i], unk_id)
            ids_np[:, 1 : L + 1] = mapped

        use_hybrid = bool(cpu_assist and dev == "mps" and M >= 8192 and Path(onnx_path).is_file())
        split_idx = int(M * 0.68) if use_hybrid else M

        print(
            f"[M2 batch_build] Encoded {M:,} {L}-char lines in {time.perf_counter()-t_enc:.2f}s; "
            f"running {dev} fp16 (0..{split_idx:,}) + CPU ONNX INT8 ({split_idx:,}..{M:,})...",
            flush=True,
        )

        preds_out = np.empty((M, L), dtype=np.uint8)
        t_gpu = time.perf_counter()

        def _run_cpu_slice(s_off: int, e_off: int) -> None:
            if s_off >= e_off:
                return
            so = ort.SessionOptions()
            so.intra_op_num_threads = 6
            so.inter_op_num_threads = 1
            so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
            cpu_bs = 256
            ones_full = np.ones((cpu_bs, L + 2), dtype=np.int64)
            for c_start in range(s_off, e_off, cpu_bs):
                c_end = min(c_start + cpu_bs, e_off)
                sub_ids = ids_np[c_start:c_end]
                sub_mask = ones_full if (c_end - c_start == cpu_bs) else np.ones_like(sub_ids)
                c_logits = sess.run(["logits"], {"input_ids": sub_ids, "attention_mask": sub_mask})[0]
                preds_out[c_start:c_end] = c_logits[:, 1 : L + 1, :].argmax(axis=-1).astype(np.uint8)

        ids_tensor = torch.from_numpy(ids_np[:split_idx])
        pending_chunks: list[tuple[int, int, torch.Tensor]] = []

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            cpu_fut = pool.submit(_run_cpu_slice, split_idx, M) if use_hybrid else None

            with torch.inference_mode():
                mdl = _get_model()
                for start in range(0, split_idx, batch_size):
                    end = min(start + batch_size, split_idx)
                    batch_gpu = ids_tensor[start:end].to(dev, non_blocking=True)
                    logits = mdl(input_ids=batch_gpu).logits
                    pred_gpu = logits[:, 1 : L + 1, :].argmax(dim=-1).to(torch.uint8)
                    pending_chunks.append((start, end, pred_gpu))

                    if len(pending_chunks) >= 16 or end == split_idx:
                        for s_i, e_i, pg in pending_chunks:
                            preds_out[s_i:e_i] = pg.cpu().numpy()
                        pending_chunks.clear()
                        if (end % (batch_size * 64) == 0) or end == split_idx:
                            elapsed = time.perf_counter() - t_gpu
                            rate = end / max(1e-6, elapsed)
                            print(
                                f"  [{L}-char {dev}] {end:,}/{split_idx:,} ({end/max(1,split_idx):.1%}) | {rate:,.0f} gpu_lines/s",
                                flush=True,
                            )

            if cpu_fut is not None:
                cpu_fut.result()

        tot_dt = time.perf_counter() - t_gpu
        print(f"  [{L}-char DONE] {M:,} lines in {tot_dt:.1f}s ({M/max(1e-6, tot_dt):,.0f} combined lines/s)", flush=True)
        return preds_out

    def _texts_sha1(texts: list[str]) -> str:
        h = hashlib.sha1()
        for t in texts:
            h.update(t.encode("utf-8"))
            h.update(b"\n")
        return h.hexdigest()

    cache_p5 = out_dir / "raw_upos_preds_5.npy"
    cache_p7 = out_dir / "raw_upos_preds_7.npy"
    cache_meta_path = out_dir / "raw_upos_cache_meta.json"
    sha1_5 = _texts_sha1(unique_5)
    sha1_7 = _texts_sha1(unique_7)
    cache_meta: dict[str, str] = {}
    if cache_meta_path.is_file():
        try:
            cache_meta = json.loads(cache_meta_path.read_text(encoding="utf-8"))
        except Exception:
            cache_meta = {}

    if limit is None and cache_p5.is_file() and cache_meta.get("sha1_5") == sha1_5:
        cached_5 = np.load(cache_p5)
        if cached_5.shape == (len(unique_5), 5):
            print("[M2 batch_build] Reusing SHA1-verified cached 5-char raw UPOS predictions!", flush=True)
            preds_5 = cached_5
        else:
            preds_5 = _infer_unique_group(unique_5, 5)
            np.save(cache_p5, preds_5)
    else:
        preds_5 = _infer_unique_group(unique_5, 5)
        if limit is None:
            np.save(cache_p5, preds_5)

    if limit is None and cache_p7.is_file() and cache_meta.get("sha1_7") == sha1_7:
        cached_7 = np.load(cache_p7)
        if cached_7.shape == (len(unique_7), 7):
            print("[M2 batch_build] Reusing SHA1-verified cached 7-char raw UPOS predictions!", flush=True)
            preds_7 = cached_7
        else:
            preds_7 = _infer_unique_group(unique_7, 7)
            np.save(cache_p7, preds_7)
    else:
        preds_7 = _infer_unique_group(unique_7, 7)
        if limit is None:
            np.save(cache_p7, preds_7)

    if limit is None:
        cache_meta_path.write_text(
            json.dumps({"sha1_5": sha1_5, "sha1_7": sha1_7}, indent=2) + "\n",
            encoding="utf-8",
        )

    # Free GPU memory promptly if PyTorch model was loaded
    if model is not None:
        del model
        if dev == "mps":
            torch.mps.empty_cache()

    # 4. Decode rhythm, coarse UPOS, dynamic semantic masks, and intra-line topology for unique texts,
    #    then scatter into contiguous [0..N-1] arrays!
    t_dec = time.perf_counter()

    def _decode_unique_features(texts: list[str], preds: np.ndarray, L: int) -> tuple[
        np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
    ]:
        M = len(texts)
        u_upos = np.full((M, 7), 11, dtype=np.uint8)
        u_func = np.zeros(M, dtype=np.uint8)
        u_neg = np.zeros(M, dtype=np.uint8)
        u_rhy = np.zeros(M, dtype=np.uint8)
        u_topo = np.zeros(M, dtype=np.uint8)
        u_sp = np.zeros(M, dtype=np.uint8)
        u_sem = np.zeros((M, 7), dtype=np.uint16)

        for idx_u, txt in enumerate(texts):
            res = decode_upos_sequence(txt, preds[idx_u], id2label)
            s_masks = semantics.compute_line_sem_masks(txt, res)
            _, tid = compute_intra_topo(txt)
            sp_code, _ = detect_self_pair(txt, res.word_spans, res.coarse_upos, s_masks, res.func_mask)

            u_upos[idx_u, :L] = res.coarse_upos
            u_func[idx_u] = int(res.func_mask)
            u_neg[idx_u] = 1 if res.has_neg_polarity else 0
            u_rhy[idx_u] = res.rhythm_id
            u_topo[idx_u] = tid
            u_sp[idx_u] = sp_code
            u_sem[idx_u, :L] = s_masks

        return u_upos, u_func, u_neg, u_rhy, u_topo, u_sp, u_sem

    u5_upos, u5_func, u5_neg, u5_rhy, u5_topo, u5_sp, u5_sem = _decode_unique_features(unique_5, preds_5, 5)
    u7_upos, u7_func, u7_neg, u7_rhy, u7_topo, u7_sp, u7_sem = _decode_unique_features(unique_7, preds_7, 7)

    mask_5 = lengths == 5
    mask_7 = ~mask_5
    idx_5 = line_u_idx[mask_5]
    idx_7 = line_u_idx[mask_7]

    coarse_upos[mask_5] = u5_upos[idx_5]
    func_mask[mask_5] = u5_func[idx_5]
    neg_flag[mask_5] = u5_neg[idx_5]
    rhythm_id[mask_5] = u5_rhy[idx_5]
    intra_topo_id[mask_5] = u5_topo[idx_5]
    self_pair[mask_5] = u5_sp[idx_5]
    sem_masks[mask_5] = u5_sem[idx_5]

    coarse_upos[mask_7] = u7_upos[idx_7]
    func_mask[mask_7] = u7_func[idx_7]
    neg_flag[mask_7] = u7_neg[idx_7]
    rhythm_id[mask_7] = u7_rhy[idx_7]
    intra_topo_id[mask_7] = u7_topo[idx_7]
    self_pair[mask_7] = u7_sp[idx_7]
    sem_masks[mask_7] = u7_sem[idx_7]

    print(f"[M2 batch_build] Decoded & scattered all {N:,} profiles in {time.perf_counter()-t_dec:.2f}s")

    # 5. Persist BOTH mmap-ready `.npy` files AND `corpus_profiles.npz`
    arrays: dict[str, np.ndarray] = {
        "tone_bits": tone_bits,
        "coarse_upos": coarse_upos,
        "func_mask": func_mask,
        "neg_flag": neg_flag,
        "rhythm_id": rhythm_id,
        "intra_topo_id": intra_topo_id,
        "self_pair": self_pair,
        "sem_masks": sem_masks,
        "lengths": lengths,
        "poem_ids": poem_ids,
    }
    for name, arr in arrays.items():
        np.save(out_dir / f"{name}.npy", arr)
    npz_path = out_dir / "corpus_profiles.npz"
    np.savez(npz_path, **arrays)

    # Compute dual-bucket tail redundancy statistics (§2.1: < 8%)
    tail_positions = lengths.astype(np.int64) - 1
    tail_tones = tone_bits[np.arange(N), tail_positions]
    dual_tail_ratio = float((tail_tones == 3).mean())

    total_sec = time.perf_counter() - t_start
    summary = {
        "num_lines": N,
        "unique_5_char": len(unique_5),
        "unique_7_char": len(unique_7),
        "locked_regulated_ping_tails": len(locked_ping_lids),
        "dual_bucket_tail_ratio": round(dual_tail_ratio, 4),
        "device": dev,
        "batch_size": batch_size,
        "elapsed_sec": round(total_sec, 2),
        "npz_path": str(npz_path),
    }
    (out_dir / "metadata.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[M2 batch_build] DONE in {total_sec:.1f}s! Summary: {summary}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Stage S2 full-corpus linguistic profiles on MPS/GPU.")
    parser.add_argument("--db", type=Path, default=CORPUS_DB_PATH)
    parser.add_argument("--out-dir", type=Path, default=PROFILES_DIR)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--no-cpu-assist", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    build_corpus_profiles(
        corpus_db_path=args.db,
        output_dir=args.out_dir,
        batch_size=args.batch_size,
        device=args.device,
        cpu_assist=not args.no_cpu_assist,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
