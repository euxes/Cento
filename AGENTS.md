# Cento Repository Agent Contract

## Commands & Gates

- Environment: Python 3.12 managed by `uv` (`.venv/`), frontend in `web/` managed by `pnpm`.
- `make download`: Fetch open-source corpora, Wikisource canonical traditional texts, and external academic weights into git-ignored `data/external/`.
- `make build`: End-to-end build (`corpus.sqlite` -> M2 profiles & `upos_int8.onnx` -> M4 4-bucket 32B arrays & FAISS `SQ8` -> M3 3-judge dataset -> M5 `reranker_int8.onnx` -> M6 Optuna `config/weights.json` -> M8 `web/dist/`).
- `make test`: Run all unit, poetic gate, and integration assertions (`pytest tests/`).
- `make test-e2e`: Run Playwright full-stack browser E2E suite (`./web/node_modules/.bin/playwright test`).
- `make bench`: Run 10-concurrency SSE load & `<2.5 GB` steady-state RSS gate (`python -m cento.cli bench --concurrency 10 --requests 100 --strict`).
- `make feedback-tune`: Jointly calibrate `config/weights.json` & export contrastive `hard_negatives.json` from persisted user feedback (`data/feedback/feedback.sqlite`).
- `make demo`: Start single-worker `Quart + Hypercorn` server with full warmup (`http://127.0.0.1:8000`).

## Non-Obvious Pitfalls & Invariants

1. **Canonical Traditional Source of Truth**: Never apply `t2s` simplified conversion to stored lines, rhyme tables, or semantic lookup keys (`雲≠云`, `隻≠只`, `乾≠幹≠干`, `餘≠余`, `穀≠谷`, `蘋≠苹`, `發≠髮`). Use `t2s` strictly for `*_simp` presentation fields.
2. **WordPiece `vocab.txt` `U+2028` Line-Split Trap**: `hfl/rbt3` `vocab.txt` contains `U+2028` (Unicode Line Separator) at token 342 and `##\u2028` at token 13501. Never parse `vocab.txt` with Python `.splitlines()`, which splits `U+2028` and shifts every downstream CJK `token_id` by `+1/+2`; always use `.rstrip("\n").split("\n")`.
3. **Cross-Encoder Canonical Slot Order**: `OnnxReranker` (`max_length=18`) expects `[CLS] upper_ze [SEP] lower_ping [SEP]`. Whenever querying a Ping-tail line (`inferred_role == "down"`), place the candidate upper line in slot 1 and the query in slot 2.
4. **macOS arm64 Concurrency & Steady-State RSS (`<2.5 GB`)**:
   - In offline scripts loading both `faiss` and `torch`, `import faiss` before `torch` to avoid dual-`libomp.dylib` aborts; online FAISS `SQ8` buckets use TLS-isolated handles with `omp_set_num_threads(1)` and zero-copy `ctypes` code views.
   - Instantiate all ONNX Runtime CPU sessions (`upos_int8.onnx`, `ccpoem_int8.onnx`, `reranker_int8.onnx`) with `enable_cpu_mem_arena=False` and `enable_mem_pattern=False`, micro-batch reranking (`chunk_size=32`), store `zlib`-compressed bytes in `search_cache`, and keep `corpus.sqlite` on `mode=ro` OS page-cache `pread` (`mmap_size=0`) so 10-concurrency steady-state RSS remains `~2.36 GB`.
5. **License Isolation**: Keep `data/` git-ignored and excluded from Docker layers; never commit or redistribute non-free academic weights (`BERT_CCPoem_v1`, HIT Cilin) or `AGPL-3.0` (`couplet-dataset`) artifacts inside this `GPL-3.0` repository.
6. **`lzh_kyoto` `VerbForm=Part` Adjectival Collapse Trap**: `KoichiYasuoka/roberta-classical-chinese-base-upos` encodes classical attributive adjectives (`白雲`, `眾船`, `高人`, `忙事`, `落木`) as `VERB|...VerbForm=Part` rather than `ADJ`. Never drop `FEATS` via `.split("|")[0]` alone—always map non-negative `VerbForm=Part` to coarse ID `3 (ADJ)` so modifier-noun phrases (`ADJ+NOUN`) stay cleanly separated from verb-object phrases (`VERB+NOUN`, e.g. `對酒`, `持杯`).
7. **Same-Position Collision Particle Boundary & Feedback DB Isolation**: Inter-line same-position repeat exemption applies strictly to `SAME_POS_EXEMPT_PARTICLES` (`之其而於于乎者也哉焉矣`), never to negation or prepositional verbs (`不/無/以/為`). Interactive feedback writes exclusively to `data/feedback/feedback.sqlite` (WAL), preserving `corpus.sqlite` strictly `mode=ro`.
8. **Cross-Architecture `x86_64 AVX2` `VPMADDUBSW` ONNX Quantization & Batch-Invariance Rule**: On Intel/AMD `x86_64 AVX2` CPUs without AVX-512 VNNI, default `quantize_dynamic(..., weight_type=QuantType.QInt8)` (`QUInt8 × QInt8` `U8S8`) invokes 16-bit signed saturating `VPMADDUBSW` instructions that overflow on high-activation transformer channels, corrupting classical UPOS tags and Cross-Encoder scores relative to `arm64`. Always export signed `QInt8` `MatMul` weights with `per_channel=True, reduce_range=True` (7-bit `[-64, 64]`, `2 × 255 × 64 = 32640 <= 32767` -> strictly zero AVX2 saturation, paired with FP32 micro-bypass on spike channels and zero-weight sentinel channels for bit-exact `B=1` vs `B=32` batch invariance) or unsigned `QuantType.QUInt8` (`U8U8`, e.g. non-final `Attention` and `ccpoem_int8.onnx`), and configure every ORT CPU session with `session.intra_op.allow_spinning = "0"`.
