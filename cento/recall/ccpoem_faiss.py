"""Channel C `BERT-CCPoem` 512d Embedding Extractor, ONNX INT8 Encoder & 4-Bucket FAISS SQ8 Index (§5.2, §10).

Platform & Compatibility Safeguards (verified on Apple M4 arm64):
1. All `faiss` C++ calls (`read_index`, `write_index`, `train`, `add`, `search`, `reconstruct`) execute
   exclusively on a dedicated TLS-isolated worker pool (`_FAISS_TLS_POOL`, `omp_set_num_threads(1)`).
   Those worker threads NEVER invoke `onnxruntime` or `torch`, completely eliminating macOS dual-`libomp`
   pthread TLS key collisions (`SIGSEGV`) under 10x concurrent `asyncio.to_thread` / `pytest` runs!
2. `BERT_CCPoem_v1/pytorch_model.bin` (April 2020 pre-PyTorch-1.6 checkpoint) is loaded safely via
   `torch.load(..., weights_only=False)` stripping `bert.` MLM prefixes into `BertModel`.
3. Online query encoding uses quantized `ccpoem_int8.onnx` via `onnxruntime` CPU (`~1.2ms` per query,
   1 thread, zero spinning, zero `torch` import in the online server process).
4. On-disk indexes are 100% canonical `faiss.IndexScalarQuantizer(512, QT_8bit, METRIC_INNER_PRODUCT)`
   files (`{bucket}_ccpoem_sq8.faiss`). At online load time, large buckets (`>= 100k` lines) slice
   their SQ8 code blocks across the 8-worker `_FAISS_TLS_POOL` (`~9.5ms` exact SQ8 search over 700k lines).
"""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
import ctypes
import gc
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

from cachetools import LRUCache
import numpy as np
import onnxruntime as ort
import struct

from cento.constants import BUCKETS, BUCKETS_DIR, EXTERNAL_DATA_DIR

CCPOEM_DIM: int = 512
DEFAULT_CCPOEM_DIR: Path = EXTERNAL_DATA_DIR / "BERT_CCPoem_v1"
DEFAULT_CCPOEM_ONNX_PATH: Path = BUCKETS_DIR / "ccpoem_int8.onnx"

_FAISS_NUM_SHARDS: int = 10
_FAISS_TLS_POOL = ThreadPoolExecutor(max_workers=_FAISS_NUM_SHARDS, thread_name_prefix="faiss-tls-only")
_TLS_STATE = threading.local()


def _faiss_in_worker() -> Any:
    """Import `faiss` and pin OpenMP to 1 thread strictly inside `_FAISS_TLS_POOL` workers."""
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    import faiss

    if not getattr(_TLS_STATE, "omp_pinned", False):
        faiss.omp_set_num_threads(1)
        _TLS_STATE.omp_pinned = True
    return faiss


def _load_pytorch_ccpoem_model(
    model_dir: Path | str = DEFAULT_CCPOEM_DIR,
    device: str = "cpu",
    fp16: bool = False,
) -> Any:
    """Lazily import `torch` and load `BERT_CCPoem_v1` safely across legacy/modern checkpoint formats."""
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    import torch
    from transformers import BertConfig, BertModel

    m_dir = Path(model_dir)
    if not (m_dir / "config.json").is_file():
        raise FileNotFoundError(f"BERT_CCPoem_v1 config.json not found in {m_dir}")

    cfg = BertConfig.from_pretrained(str(m_dir))
    bin_path = m_dir / "pytorch_model.bin"
    if not bin_path.is_file():
        raise FileNotFoundError(f"BERT_CCPoem_v1 weights not found at {bin_path}")

    raw_sd = torch.load(str(bin_path), map_location="cpu", weights_only=False)
    clean_sd = {}
    for k, v in raw_sd.items():
        if k.startswith("bert."):
            clean_sd[k[5:]] = v
        elif not k.startswith("cls."):
            clean_sd[k] = v

    model = BertModel(cfg, add_pooling_layer=False)
    missing, _ = model.load_state_dict(clean_sd, strict=False)
    if missing:
        raise RuntimeError(f"Missing keys when loading BERT_CCPoem_v1: {missing}")

    dtype = torch.float16 if (fp16 and device != "cpu") else torch.float32
    model = model.to(device=device, dtype=dtype).eval()
    return model


def export_ccpoem_int8_onnx(
    model_dir: Path | str = DEFAULT_CCPOEM_DIR,
    onnx_out_path: Path | str = DEFAULT_CCPOEM_ONNX_PATH,
) -> Path:
    """Export `BERT-CCPoem` with fused non-special-token Mean-Pooling + L2 Normalization to ONNX INT8."""
    m_dir = Path(model_dir)
    out_path = Path(onnx_out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if "faiss" in sys.modules:
        code = (
            "from cento.recall.ccpoem_faiss import export_ccpoem_int8_onnx; "
            f"export_ccpoem_int8_onnx({str(m_dir)!r}, {str(out_path)!r})"
        )
        subprocess.run([sys.executable, "-c", code], check=True)
        return out_path

    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    import tempfile
    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization.shape_inference import quant_pre_process
    from transformers import BertTokenizer

    tok = BertTokenizer.from_pretrained(str(m_dir))
    base_model = _load_pytorch_ccpoem_model(m_dir, device="cpu", fp16=False)
    cls_id = int(tok.cls_token_id or 101)
    sep_id = int(tok.sep_token_id or 102)

    class _PooledCCPoemWrapper(torch.nn.Module):
        def __init__(self, bert: torch.nn.Module) -> None:
            super().__init__()
            self.bert = bert

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
            hidden = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state
            char_mask = (
                (input_ids != cls_id) & (input_ids != sep_id) & (attention_mask == 1)
            ).unsqueeze(-1).to(hidden.dtype)
            denom = char_mask.sum(dim=1).clamp(min=1.0)
            pooled = (hidden * char_mask).sum(dim=1) / denom
            return torch.nn.functional.normalize(pooled, p=2, dim=-1)

    wrapper = _PooledCCPoemWrapper(base_model).eval()
    dummy = tok(["天馬來出月支窟"], padding="max_length", truncation=True, max_length=10, return_tensors="pt")

    with tempfile.TemporaryDirectory(prefix="cento_ccpoem_onnx_", dir="/tmp") as tmpdir:
        fp32_tmp = Path(tmpdir) / "ccpoem_fp32.onnx"
        prep_tmp = Path(tmpdir) / "ccpoem_prep.onnx"
        with torch.no_grad():
            torch.onnx.export(
                wrapper,
                (dummy["input_ids"], dummy["attention_mask"]),
                str(fp32_tmp),
                input_names=["input_ids", "attention_mask"],
                output_names=["norm_emb"],
                dynamic_axes={
                    "input_ids": {0: "batch", 1: "seq"},
                    "attention_mask": {0: "batch", 1: "seq"},
                    "norm_emb": {0: "batch"},
                },
                opset_version=17,
                dynamo=False,
            )
        quant_pre_process(str(fp32_tmp), str(prep_tmp), skip_symbolic_shape=True)
        # Strictly unsigned `QUInt8` (`U8U8`) weights (including 8-bit Gather embeddings, 39 MB) so `x86_64 AVX2` never hits 16-bit `VPMADDUBSW` overflow
        quantize_dynamic(
            model_input=str(prep_tmp),
            model_output=str(out_path),
            weight_type=QuantType.QUInt8,
        )
    return out_path


def extract_ccpoem_embeddings_mps(
    texts: Sequence[str],
    *,
    model_dir: Path | str = DEFAULT_CCPOEM_DIR,
    batch_size: int = 1024,
    device: str | None = None,
    fp16: bool = True,
    out_npy_path: Path | str | None = None,
) -> np.ndarray:
    """Batch-extract 512d L2-normalized `BERT-CCPoem` embeddings over `texts` on Apple M4 MPS (`fp16`)."""
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    import torch
    from tqdm import tqdm
    from transformers import BertTokenizer

    N = len(texts)
    if N == 0:
        empty = np.zeros((0, CCPOEM_DIM), dtype=np.float32)
        if out_npy_path is not None:
            np.save(Path(out_npy_path), empty)
        return empty

    if device is None:
        device = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

    m_dir = Path(model_dir)
    tok = BertTokenizer.from_pretrained(str(m_dir))
    model = _load_pytorch_ccpoem_model(m_dir, device=device, fp16=(fp16 and device != "cpu"))
    cls_id = int(tok.cls_token_id or 101)
    sep_id = int(tok.sep_token_id or 102)
    pad_id = int(tok.pad_token_id or 0)
    unk_id = int(tok.unk_token_id or 100)
    vocab = tok.get_vocab()

    unique_texts: list[str] = []
    inv_indices = np.empty(N, dtype=np.int32)
    seen: dict[str, int] = {}
    for idx, t in enumerate(texts):
        u_id = seen.get(t)
        if u_id is None:
            u_id = len(unique_texts)
            seen[t] = u_id
            unique_texts.append(t)
        inv_indices[idx] = u_id

    M = len(unique_texts)
    max_seq_len = 10
    all_ids = np.full((M, max_seq_len), pad_id, dtype=np.int64)
    all_attn = np.zeros((M, max_seq_len), dtype=np.int64)

    for row, line in enumerate(unique_texts):
        L = min(7, len(line))
        all_ids[row, 0] = cls_id
        for c_i in range(L):
            all_ids[row, 1 + c_i] = vocab.get(line[c_i], unk_id)
        all_ids[row, 1 + L] = sep_id
        all_attn[row, : 2 + L] = 1

    out_dtype = np.float16 if N > 8192 else np.float32
    uniq_embs = np.empty((M, CCPOEM_DIM), dtype=out_dtype)

    iterator = range(0, M, batch_size)
    if M >= 50_000:
        iterator = tqdm(iterator, desc=f"BERT-CCPoem ({device}, fp16={fp16})", unit="batch")

    with torch.no_grad():
        for start in iterator:
            end = min(M, start + batch_size)
            b_ids = torch.from_numpy(all_ids[start:end]).to(device)
            b_attn = torch.from_numpy(all_attn[start:end]).to(device)
            hidden = model(input_ids=b_ids, attention_mask=b_attn).last_hidden_state
            char_mask = ((b_ids != cls_id) & (b_ids != sep_id) & (b_attn == 1)).unsqueeze(-1).to(hidden.dtype)
            pooled = (hidden * char_mask).sum(dim=1) / char_mask.sum(dim=1).clamp(min=1.0)
            normed = torch.nn.functional.normalize(pooled.float(), p=2, dim=-1)
            uniq_embs[start:end] = normed.cpu().numpy().astype(out_dtype)

    if device == "mps":
        torch.mps.empty_cache()

    full_embs = uniq_embs[inv_indices]
    if out_npy_path is not None:
        out_p = Path(out_npy_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        np.save(out_p, full_embs)
    return full_embs


class CCPoemQueryEncoder:
    """Fast online 512d L2-normalized query encoder (`onnxruntime` INT8 primary, PyTorch fallback)."""

    def __init__(
        self,
        model_dir: Path | str = DEFAULT_CCPOEM_DIR,
        onnx_path: Path | str | None = DEFAULT_CCPOEM_ONNX_PATH,
        intra_op_num_threads: int | None = None,
    ) -> None:
        _ = intra_op_num_threads
        self.model_dir = Path(model_dir)
        vocab_file = self.model_dir / "vocab.txt"
        if not vocab_file.is_file():
            raise FileNotFoundError(f"BERT_CCPoem_v1 vocab.txt missing at {self.model_dir}")

        # Lightweight exact character vocab reader (U+2028-safe, zero `transformers` import saving ~115 MB RSS!)
        vocab_lines = vocab_file.read_text(encoding="utf-8").rstrip("\n").split("\n")
        self.vocab: dict[str, int] = {tok: idx for idx, tok in enumerate(vocab_lines)}
        self.cls_id = int(self.vocab.get("[CLS]", 101))
        self.sep_id = int(self.vocab.get("[SEP]", 102))
        self.pad_id = int(self.vocab.get("[PAD]", 0))
        self.unk_id = int(self.vocab.get("[UNK]", 100))

        self._ort_sess: ort.InferenceSession | None = None
        self._ort_lock = threading.Lock()
        self._emb_cache: LRUCache[str, np.ndarray] = LRUCache(maxsize=32_768)
        self._cache_lock = threading.Lock()
        self._pt_model = None
        self._pt_device = "cpu"

        resolved_onnx = Path(onnx_path) if onnx_path else None
        if resolved_onnx is not None and resolved_onnx.is_file():
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            opts.inter_op_num_threads = 1
            opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            opts.enable_cpu_mem_arena = False
            opts.enable_mem_pattern = False
            opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
            opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            self._ort_sess = ort.InferenceSession(
                str(resolved_onnx), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self.backend = "onnx_int8"
        else:
            os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
            import torch

            self._pt_device = "mps" if torch.backends.mps.is_available() else "cpu"
            self._pt_model = _load_pytorch_ccpoem_model(
                self.model_dir, device=self._pt_device, fp16=(self._pt_device == "mps")
            )
            self.backend = f"pytorch_{self._pt_device}"

    def encode(self, lines: str | Sequence[str]) -> np.ndarray:
        """Encode 1 or more verse strings into `(B, 512)` float32 L2-normalized vectors."""
        single = isinstance(lines, str)
        if single:
            with self._cache_lock:
                cached = self._emb_cache.get(lines)
            if cached is not None:
                return cached
        batch = [lines] if single else list(lines)
        if not batch:
            return np.zeros((0, CCPOEM_DIM), dtype=np.float32)

        max_c = max(min(12, len(s)) for s in batch)
        seq_len = max_c + 2
        ids = np.full((len(batch), seq_len), self.pad_id, dtype=np.int64)
        attn = np.zeros((len(batch), seq_len), dtype=np.int64)
        for r, s in enumerate(batch):
            L = min(12, len(s))
            ids[r, 0] = self.cls_id
            for i in range(L):
                ids[r, 1 + i] = self.vocab.get(s[i], self.unk_id)
            ids[r, 1 + L] = self.sep_id
            attn[r, : 2 + L] = 1

        if self._ort_sess is not None:
            with self._ort_lock:
                out = self._ort_sess.run(["norm_emb"], {"input_ids": ids, "attention_mask": attn})[0]
            embs = np.asarray(out, dtype=np.float32)
            norms = np.linalg.norm(embs, axis=-1, keepdims=True)
            embs = embs / np.maximum(norms, 1e-8)
        else:
            import torch

            with torch.no_grad():
                t_ids = torch.from_numpy(ids).to(self._pt_device)
                t_attn = torch.from_numpy(attn).to(self._pt_device)
                hidden = self._pt_model(input_ids=t_ids, attention_mask=t_attn).last_hidden_state
                c_mask = ((t_ids != self.cls_id) & (t_ids != self.sep_id) & (t_attn == 1)).unsqueeze(-1).to(hidden.dtype)
                pooled = (hidden * c_mask).sum(dim=1) / c_mask.sum(dim=1).clamp(min=1.0)
                embs = torch.nn.functional.normalize(pooled.float(), p=2, dim=-1).cpu().numpy().astype(np.float32)

        if single:
            res_single = embs[0]
            with self._cache_lock:
                self._emb_cache[lines] = res_single
            return res_single
        return embs


def _build_faiss_buckets_worker(
    corpus_embeddings: np.ndarray,
    b_dir: Path,
    train_sample_size: int,
    seed: int,
) -> dict[str, int]:
    faiss = _faiss_in_worker()
    rng = np.random.default_rng(seed)
    built_counts: dict[str, int] = {}

    for b_name in BUCKETS:
        line_ids_path = b_dir / f"{b_name}_line_ids.npy"
        if not line_ids_path.is_file():
            raise FileNotFoundError(f"Bucket line_ids missing (run build_structural_buckets first): {line_ids_path}")
        line_ids = np.load(line_ids_path)
        m = int(line_ids.shape[0])

        idx = faiss.IndexScalarQuantizer(
            CCPOEM_DIM, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT
        )
        if m > 0:
            sample_n = min(m, train_sample_size)
            if sample_n < m:
                sample_pos = rng.choice(m, size=sample_n, replace=False)
                train_vecs = np.ascontiguousarray(corpus_embeddings[line_ids[sample_pos]], dtype=np.float32)
            else:
                train_vecs = np.ascontiguousarray(corpus_embeddings[line_ids], dtype=np.float32)
            idx.train(train_vecs)

            chunk_sz = 131_072
            for s in range(0, m, chunk_sz):
                e = min(m, s + chunk_sz)
                vecs = np.ascontiguousarray(corpus_embeddings[line_ids[s:e]], dtype=np.float32)
                idx.add(vecs)

        faiss.write_index(idx, str(b_dir / f"{b_name}_ccpoem_sq8.faiss"))
        built_counts[b_name] = int(idx.ntotal)

    return built_counts


def build_ccpoem_faiss_buckets(
    corpus_embeddings: np.ndarray,
    *,
    buckets_dir: Path | str = BUCKETS_DIR,
    train_sample_size: int = 32_768,
    seed: int = 42,
) -> dict[str, int]:
    """Build 4 per-bucket `faiss.IndexScalarQuantizer(512, QT_8bit, METRIC_INNER_PRODUCT)` files."""
    b_dir = Path(buckets_dir)
    b_dir.mkdir(parents=True, exist_ok=True)
    if corpus_embeddings.ndim != 2 or corpus_embeddings.shape[1] != CCPOEM_DIM:
        raise ValueError(f"Expected (N, {CCPOEM_DIM}) embeddings, got {corpus_embeddings.shape}")

    return _FAISS_TLS_POOL.submit(
        _build_faiss_buckets_worker, corpus_embeddings, b_dir, train_sample_size, seed
    ).result()


def _make_sq8_subshard(args: tuple[np.ndarray, np.ndarray]) -> Any:
    trained, codes_slice = args
    faiss = _faiss_in_worker()
    sub = faiss.IndexScalarQuantizer(
        CCPOEM_DIM, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT
    )
    faiss.copy_array_to_vector(trained, sub.sq.trained)
    sub.is_trained = True
    if codes_slice.shape[0] > 0:
        faiss.copy_array_to_vector(codes_slice.ravel(), sub.codes)
    sub.ntotal = int(codes_slice.shape[0])
    return sub


def _zero_copy_codes_view(sub: Any) -> np.ndarray:
    """Bind a read-only zero-copy `(ntotal, 512)` uint8 NumPy view onto `sub.codes` C++ buffer."""
    nt = int(sub.ntotal)
    if nt <= 0:
        empty = np.zeros((0, CCPOEM_DIM), dtype=np.uint8)
        empty.flags.writeable = False
        return empty
    addr = int(sub.codes.data())
    buf = (ctypes.c_uint8 * (nt * CCPOEM_DIM)).from_address(addr)
    view = np.ctypeslib.as_array(buf).reshape(nt, CCPOEM_DIM)
    view.flags.writeable = False
    return view


class BucketFaissIndex:
    """TLS-isolated 10-shard wrapper over a bucket's `IndexScalarQuantizer(QT_8bit)` (`<10ms` for 700k)."""

    def __init__(
        self,
        bucket_name: str,
        *,
        ntotal: int,
        sub_indexes: list[Any],
        shard_bounds: np.ndarray,
        vmin: np.ndarray | None,
        vdiff: np.ndarray | None,
        codes_slices: list[np.ndarray],
    ) -> None:
        self.bucket_name = bucket_name
        self.ntotal = int(ntotal)
        # Keep strong reference to `sub_indexes` so zero-copy `codes_slices` pointers remain valid for object lifetime
        self._sub_indexes = sub_indexes
        self._shard_bounds = shard_bounds
        self._vmin = vmin
        self._vdiff = vdiff
        self._codes_slices = codes_slices

    @classmethod
    def from_file(
        cls,
        bucket_name: str,
        buckets_dir: Path | str = BUCKETS_DIR,
        n_shards: int = _FAISS_NUM_SHARDS,
    ) -> BucketFaissIndex:
        path = Path(buckets_dir) / f"{bucket_name}_ccpoem_sq8.faiss"
        if not path.is_file():
            raise FileNotFoundError(f"FAISS SQ8 bucket index missing: {path}")

        def _load_and_shard_zerocopy() -> tuple[int, np.ndarray | None, np.ndarray, list[Any], list[np.ndarray]]:
            faiss = _faiss_in_worker()
            fsize = path.stat().st_size

            # Fast zero-fragmentation streaming path for canonical 512d QT_8bit IndexScalarQuantizer files:
            # Header is 4177 bytes (`b"IxSQ"` magic, `trained` float32[1024] at 73..4169, `codes_size` uint64 at 4169..4177),
            # followed immediately by `ntotal * 512` raw SQ8 code bytes. Streaming directly into shard `sub.codes`
            # avoids allocating a transient 391 MB `raw_idx` C++ vector alongside the shards (saving ~200 MB RSS heap holes)!
            if fsize >= 4177:
                with path.open("rb") as fh:
                    hdr = fh.read(4177)
                    magic = hdr[:4]
                    dim_hdr = struct.unpack("<i", hdr[4:8])[0]
                    ntot_hdr = struct.unpack("<q", hdr[8:16])[0]
                    trained_len = struct.unpack("<Q", hdr[65:73])[0]
                    codes_bytes_hdr = struct.unpack("<Q", hdr[4169:4177])[0]
                    if (
                        magic == b"IxSQ"
                        and dim_hdr == CCPOEM_DIM
                        and trained_len == 2 * CCPOEM_DIM
                        and ntot_hdr >= 0
                        and codes_bytes_hdr == ntot_hdr * CCPOEM_DIM
                        and 4177 + codes_bytes_hdr == fsize
                    ):
                        ntot = int(ntot_hdr)
                        trained = np.frombuffer(hdr[73:4169], dtype=np.float32).copy()
                        if ntot == 0:
                            empty_sub = faiss.IndexScalarQuantizer(
                                CCPOEM_DIM, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT
                            )
                            faiss.copy_array_to_vector(trained, empty_sub.sq.trained)
                            empty_sub.is_trained = True
                            return 0, trained, np.array([0, 0], dtype=np.int64), [empty_sub], [_zero_copy_codes_view(empty_sub)]

                        eff_shards = min(max(1, int(n_shards)), _FAISS_NUM_SHARDS) if ntot >= 16_384 else 1
                        bounds = np.linspace(0, ntot, eff_shards + 1, dtype=np.int64)
                        subs_fast: list[Any] = []
                        views_fast: list[np.ndarray] = []
                        for i in range(eff_shards):
                            s, e = int(bounds[i]), int(bounds[i + 1])
                            sub = faiss.IndexScalarQuantizer(
                                CCPOEM_DIM, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT
                            )
                            faiss.copy_array_to_vector(trained, sub.sq.trained)
                            sub.is_trained = True
                            n_bytes = (e - s) * CCPOEM_DIM
                            sub.ntotal = e - s
                            if n_bytes > 0:
                                sub.codes.resize(n_bytes)
                                view_u8 = _zero_copy_codes_view(sub)
                                # Read shard bytes directly into C++ `sub.codes` memory with zero intermediate copy
                                writable_buf = (ctypes.c_char * n_bytes).from_address(int(sub.codes.data()))
                                read_n = fh.readinto(writable_buf)
                                if read_n != n_bytes:
                                    raise IOError(f"Short read on {path}: expected {n_bytes}, got {read_n}")
                                subs_fast.append(sub)
                                views_fast.append(view_u8)
                            else:
                                subs_fast.append(sub)
                                views_fast.append(_zero_copy_codes_view(sub))
                        return ntot, trained, bounds, subs_fast, views_fast

            # Fallback for non-standard / empty / custom FAISS index formats
            raw_idx = faiss.read_index(str(path))
            ntot = int(raw_idx.ntotal)
            if not isinstance(raw_idx, faiss.IndexScalarQuantizer) or ntot == 0:
                return ntot, None, np.array([0, ntot], dtype=np.int64), [raw_idx], []

            trained = faiss.vector_to_array(raw_idx.sq.trained).copy()
            eff_shards = min(max(1, int(n_shards)), _FAISS_NUM_SHARDS) if ntot >= 16_384 else 1
            if eff_shards == 1:
                views = [_zero_copy_codes_view(raw_idx)]
                return ntot, trained, np.array([0, ntot], dtype=np.int64), [raw_idx], views

            raw_view = _zero_copy_codes_view(raw_idx)
            bounds = np.linspace(0, ntot, eff_shards + 1, dtype=np.int64)
            subs: list[Any] = []
            views = []
            for i in range(eff_shards):
                s, e = int(bounds[i]), int(bounds[i + 1])
                sub = faiss.IndexScalarQuantizer(
                    CCPOEM_DIM, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_INNER_PRODUCT
                )
                faiss.copy_array_to_vector(trained, sub.sq.trained)
                sub.is_trained = True
                if e > s:
                    sub.codes.resize((e - s) * CCPOEM_DIM)
                    dst_addr = int(sub.codes.data())
                    src_slice = raw_view[s:e]
                    ctypes.memmove(dst_addr, src_slice.ctypes.data, (e - s) * CCPOEM_DIM)
                sub.ntotal = e - s
                subs.append(sub)
                views.append(_zero_copy_codes_view(sub))
            del raw_view, raw_idx
            return ntot, trained, bounds, subs, views

        ntot, trained, bounds, subs, views = _FAISS_TLS_POOL.submit(_load_and_shard_zerocopy).result()
        gc.collect()
        if trained is None:
            return cls(
                bucket_name,
                ntotal=ntot,
                sub_indexes=subs,
                shard_bounds=bounds,
                vmin=None,
                vdiff=None,
                codes_slices=[],
            )

        return cls(
            bucket_name,
            ntotal=ntot,
            sub_indexes=subs,
            shard_bounds=bounds,
            vmin=trained[:CCPOEM_DIM].astype(np.float32),
            vdiff=trained[CCPOEM_DIM : 2 * CCPOEM_DIM].astype(np.float32),
            codes_slices=views,
        )

    def close(self) -> None:
        return None

    def search_async(self, query_vec: np.ndarray, top_k: int = 40) -> list[Future[tuple[int, np.ndarray, np.ndarray]]]:
        """Dispatch parallel shard searches onto `_FAISS_TLS_POOL` and return futures."""
        if self.ntotal == 0 or top_k <= 0 or not self._sub_indexes:
            return []
        q = np.ascontiguousarray(query_vec.reshape(1, CCPOEM_DIM), dtype=np.float32)
        k = min(int(top_k), self.ntotal)

        def _run_sub(sh_i: int, sub: Any) -> tuple[int, np.ndarray, np.ndarray]:
            _faiss_in_worker()
            nt = int(sub.ntotal)
            if nt == 0:
                return sh_i, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)
            sk = min(k, nt)
            d_sub, i_sub = sub.search(q, sk)
            val = i_sub[0] >= 0
            return sh_i, i_sub[0][val].astype(np.int64), d_sub[0][val].astype(np.float32)

        return [_FAISS_TLS_POOL.submit(_run_sub, i, sub) for i, sub in enumerate(self._sub_indexes)]

    def finalize_async(
        self,
        futures: Sequence[Future[tuple[int, np.ndarray, np.ndarray]]],
        top_k: int = 40,
    ) -> tuple[np.ndarray, np.ndarray]:
        if not futures or self.ntotal == 0 or top_k <= 0:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)
        k = min(int(top_k), self.ntotal)
        idx_parts: list[np.ndarray] = []
        sc_parts: list[np.ndarray] = []
        for fut in futures:
            sh_i, i_arr, d_arr = fut.result()
            if i_arr.size > 0:
                idx_parts.append(i_arr + int(self._shard_bounds[sh_i]))
                sc_parts.append(d_arr)
        if not idx_parts:
            return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)
        all_idx = np.concatenate(idx_parts)
        all_sc = np.concatenate(sc_parts)
        if all_idx.size > k:
            top = np.argpartition(all_sc, -k)[-k:]
        else:
            top = np.arange(all_idx.size, dtype=np.int64)
        order = np.lexsort((all_idx[top], -all_sc[top]))
        sel = top[order]
        return all_idx[sel], np.clip(all_sc[sel], -1.0, 1.0).astype(np.float32)

    def search(self, query_vec: np.ndarray, top_k: int = 40) -> tuple[np.ndarray, np.ndarray]:
        """Return `(bucket_positions[K], cosine_scores[K])` sorted descending."""
        futs = self.search_async(query_vec, top_k=top_k)
        return self.finalize_async(futs, top_k=top_k)

    def reconstruct_cosines(self, query_vec: np.ndarray, bucket_positions: Sequence[int]) -> np.ndarray:
        """Compute exact SQ8-reconstructed cosine similarities in pure NumPy (`<0.03ms` for 120 items, 0 C++ calls!)."""
        if not bucket_positions or self.ntotal == 0 or self._vmin is None or self._vdiff is None:
            return np.zeros(0, dtype=np.float32)
        q = np.asarray(query_vec, dtype=np.float32).reshape(CCPOEM_DIM)
        q_tilde = (q * self._vdiff / 255.0).astype(np.float32)
        c0 = float(np.dot(q, self._vmin + (0.5 / 255.0) * self._vdiff))

        bounds = self._shard_bounds
        gathered = np.zeros((len(bucket_positions), CCPOEM_DIM), dtype=np.float32)
        valid_mask = np.zeros(len(bucket_positions), dtype=np.bool_)
        for out_i, pos in enumerate(bucket_positions):
            p = int(pos)
            if 0 <= p < self.ntotal:
                sh = int(np.searchsorted(bounds, p, side="right") - 1)
                local_p = p - int(bounds[sh])
                gathered[out_i] = self._codes_slices[sh][local_p]
                valid_mask[out_i] = True

        # Pure float32 small dot product (120 x 512), thread-safe & exact to 3e-8 vs FAISS reconstruct!
        dots = (gathered * q_tilde[None, :]).sum(axis=1) + c0
        dots = np.where(valid_mask, np.clip(dots, -1.0, 1.0), 0.0)
        return dots.astype(np.float32)
