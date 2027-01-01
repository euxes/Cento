"""Stage S1 (M1 Corpus Engineering) unit, schema, behavioral anchor, and Go/No-Go gate tests."""

from __future__ import annotations

import json
import sqlite3
import subprocess
from pathlib import Path

import pytest

from cento.constants import CORPUS_DB_PATH, FORBIDDEN_T2S_COLLAPSE_PAIRS, PROJECT_ROOT
from cento.corpus.builder import build_corpus_sqlite
from cento.corpus.lvsui import FiveGramPoemIndex, bounded_edit_distance
from cento.corpus.normalizer import (
    is_pure_cjk_hanzi,
    normalize_traditional,
    segment_poem_paragraphs,
    strip_inline_notes,
    verify_no_t2s_collapse,
)


# ---------------------------------------------------------------------------
# 1. Unit & Negative/Error-Path Tests (Orthographic Normalization & Segmentation)
# ---------------------------------------------------------------------------
def test_variant_normalization_preserves_canonical_distinctions() -> None:
    """Verify orthographic variants normalize cleanly while strictly preserving t2s-sensitive pairs."""
    verify_no_t2s_collapse()

    # Mandated §3.1 variant normalizations
    assert normalize_traditional("千峯萬壑") == "千峰萬壑"
    assert normalize_traditional("綺疎風煙") == "綺疏風煙"
    assert normalize_traditional("山裡白雲") == "山裏白雲"
    assert normalize_traditional("飛觀迴凌虛") == "飛觀回凌虛"
    assert normalize_traditional("一箇竹牕") == "一個竹窗"
    assert normalize_traditional("太𤣥經與栁樹") == "太玄經與柳樹"

    # Strict non-collapse assertions on classical minimal pairs
    for trad_a, trad_b in FORBIDDEN_T2S_COLLAPSE_PAIRS:
        assert normalize_traditional(trad_a) == trad_a
        assert normalize_traditional(trad_b) == trad_b
        assert normalize_traditional(trad_a) != normalize_traditional(trad_b)


def test_strip_inline_notes_and_segment_edge_cases() -> None:
    """Test nested/cross-paragraph bracket stripping, lacuna rejection, and non-5/7 filtering."""
    assert segment_poem_paragraphs([]) is None
    assert segment_poem_paragraphs(["", "   "]) is None
    assert segment_poem_paragraphs(["（此詩一作某人作，見《全唐詩》卷三）"]) is None

    # Cross-paragraph editorial note + quotes + lacuna line + non-5/7 line
    paras = [
        "「秦川雄帝宅（一作京宅，",
        "見某本）」，函谷壯皇居。",
        "綺殿□尋起，離宮百雉餘。",
        "嗟哉四言，風煙出綺疎！",
    ]
    seg = segment_poem_paragraphs(paras)
    assert seg is not None
    # Total clauses = 6 (3 couplets), preserving original couplet_idx & side even when middle clauses drop!
    assert seg.total_lines == 6
    texts = [(ln.couplet_idx, ln.side, ln.raw_text, ln.norm_text) for ln in seg.lines]
    assert texts == [
        (0, 0, "秦川雄帝宅", "秦川雄帝宅"),
        (0, 1, "函谷壯皇居", "函谷壯皇居"),
        # (1, 0) dropped due to '□', (1, 1) preserved at original side=1!
        (1, 1, "離宮百雉餘", "離宮百雉餘"),
        # (2, 0) dropped due to len=4, (2, 1) preserved with 疎->疏 normalization!
        (2, 1, "風煙出綺疎", "風煙出綺疏"),
    ]


def test_builder_missing_source_raises_explicit_error(tmp_path: Path) -> None:
    """Error path closure: missing input shards must raise FileNotFoundError, never silently produce empty DB."""
    out_db = tmp_path / "missing.sqlite"
    with pytest.raises(FileNotFoundError):
        build_corpus_sqlite(
            db_path=out_db,
            poetry_dir=tmp_path / "nonexistent_poetry",
            lvsui_json_path=tmp_path / "nonexistent_lvsui.json",
        )
    assert not out_db.exists()


def test_five_gram_index_edit_distance_anchoring() -> None:
    """Verify 5-gram sliding window tolerates <=4 textual variants (e.g. 白雲去 vs 黃鶴去)."""
    idx = FiveGramPoemIndex()
    corp_lines = [
        (10, "昔人已乘黃鶴去"),
        (11, "此地空餘黃鶴樓"),
        (12, "黃鶴一去不復返"),
        (13, "白雲千載空悠悠"),
        (14, "晴川歷歷漢陽樹"),
        (15, "芳草萋萋鸚鵡洲"),
        (16, "日暮鄉關何處是"),
        (17, "煙波江上使人愁"),
    ]
    idx.add_poem_clauses(poem_id=42, author="崔顥", title="黃鶴樓", clause_entries=corp_lines)

    siku_stream = (
        "昔人已乘白雲去此地空餘黃鶴樓黃鶴一去不復返白雲千載空悠悠"
        "晴川歷歷漢陽樹芳草萋萋鸚鵡洲日暮鄉關何處是煙波江上使人愁"
    )
    assert bounded_edit_distance(siku_stream, "".join(t for _, t in corp_lines), max_d=4) == 2
    hit = idx.match(siku_stream, meter=7, hint_author="崔顥", max_distance=4)
    assert hit is not None
    win, dist = hit
    assert win.poem_id == 42
    assert dist == 2


# ---------------------------------------------------------------------------
# 2. Full Artifact Verification on `data/processed/corpus.sqlite` (Stage S1 Gates)
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def corpus_conn() -> sqlite3.Connection:
    assert CORPUS_DB_PATH.is_file(), f"Expected built corpus DB at {CORPUS_DB_PATH}"
    uri = f"{CORPUS_DB_PATH.resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    conn.row_factory = sqlite3.Row
    yield conn
    conn.close()


def test_s1_schema_and_contiguous_line_ids(corpus_conn: sqlite3.Connection) -> None:
    """`line_id` MUST be a contiguous `0..N-1` primary key so downstream `.npy` arrays align by index."""
    row = corpus_conn.execute(
        "SELECT COUNT(*) AS cnt, MIN(line_id) AS min_id, MAX(line_id) AS max_id FROM lines"
    ).fetchone()
    assert row is not None
    total_lines = int(row["cnt"])
    assert total_lines >= 2_550_000, f"Expected ~2.6M-2.8M 5/7-char lines, got {total_lines}"
    assert int(row["min_id"]) == 0
    assert int(row["max_id"]) == total_lines - 1

    # Zero invalid line lengths or length mismatches
    bad_len = corpus_conn.execute(
        "SELECT COUNT(*) FROM lines WHERE length NOT IN (5, 7) OR LENGTH(norm_text) != length"
    ).fetchone()[0]
    assert bad_len == 0

    # Sample 5,000 lines across the table to verify pure CJK Hanzi (no □, brackets, punctuation)
    sampled = corpus_conn.execute(
        "SELECT norm_text FROM lines WHERE line_id % 500 = 0"
    ).fetchall()
    assert len(sampled) >= 5000
    for r in sampled:
        assert is_pure_cjk_hanzi(r["norm_text"]), f"Impure Hanzi line found: {r['norm_text']!r}"


def test_s1_zero_t2s_character_collapse_in_real_corpus(corpus_conn: sqlite3.Connection) -> None:
    """Verify real Tang/Song lines preserve distinct Traditional characters without t2s collapse."""
    # Check distinct occurrences in actual stored `norm_text`
    probes = [
        ("白雲", "云何"),
        ("孤雲", "誰云"),
        ("一隻", "只今"),
        ("乾坤", "才幹"),
        ("乾坤", "干戈"),
        ("空餘", "余亦"),
        ("五穀", "空谷"),
        ("白蘋", "食野之苹"),
        ("白髮", "朝發"),
        ("山裏", "千里"),
    ]
    for phrase_trad_a, phrase_trad_b in probes:
        cnt_a = corpus_conn.execute(
            "SELECT COUNT(*) FROM lines WHERE norm_text LIKE ?", (f"%{phrase_trad_a}%",)
        ).fetchone()[0]
        assert cnt_a > 0, f"Expected Traditional phrase {phrase_trad_a!r} in corpus, got 0!"
        if len(phrase_trad_b) <= 3:
            cnt_b = corpus_conn.execute(
                "SELECT COUNT(*) FROM lines WHERE norm_text LIKE ?", (f"%{phrase_trad_b}%",)
            ).fetchone()[0]
            assert cnt_b > 0, f"Expected distinct classical phrase {phrase_trad_b!r} in corpus, got 0!"

    # Simplified-only forms like 发/东/风/马/鸟 must be absent or virtually zero in canonical Tang/Song corpus
    for simp_only in ("天马", "春风", "黄鹂", "彩凤", "灵犀"):
        cnt_s = corpus_conn.execute(
            "SELECT COUNT(*) FROM lines WHERE norm_text LIKE ?", (f"%{simp_only}%",)
        ).fetchone()[0]
        assert cnt_s == 0, f"Simplified corruption {simp_only!r} found in {cnt_s} rows!"


def test_s1_appendix_a_behavioral_anchors_present(corpus_conn: sqlite3.Connection) -> None:
    """Verify all Tang/Song behavioral anchor lines from §2.4 and Appendix A exist in `lines`."""
    mandatory_anchors = [
        "春風飲餞灞陵原",
        "中巴之東巴東山",
        "山光悅鳥性",
        "潭影空人心",
        "酒債尋常行處有",
        "人生七十古來稀",
        "即從巴峽穿巫峽",
        "便下襄陽向洛陽",
        "身無綵鳳雙飛翼",  # Complete Tang Poems canonical text uses 綵鳳
        "心有靈犀一點通",
        "兩個黃鸝鳴翠柳",
        "一行白鷺上青天",
        "風急天高猿嘯哀",
        "渚清沙白鳥飛回",
        "無邊落木蕭蕭下",
        "不盡長江袞袞來",  # Complete Tang Poems canonical Du Fu text uses 袞袞
        "黃鶴一去不復返",
        "白雲千載空悠悠",
    ]
    for anchor in mandatory_anchors:
        row = corpus_conn.execute(
            "SELECT line_id, poem_id FROM lines WHERE norm_text = ? LIMIT 1", (anchor,)
        ).fetchone()
        assert row is not None, f"Mandatory Appendix A anchor missing from corpus.sqlite: {anchor!r}"


def test_s1_yingkui_lvsui_gate_and_variants(corpus_conn: sqlite3.Connection) -> None:
    """Verify Stage S1 hard gates on `lvsui_poems` (3014±2%, >=90% match rate) and `line_variants`."""
    total = corpus_conn.execute("SELECT COUNT(*) FROM lvsui_poems").fetchone()[0]
    assert 2954 <= total <= 3074, f"Lvsui count {total} outside 3014 ± 2% [2954, 3074]"

    matched = corpus_conn.execute(
        "SELECT COUNT(*) FROM lvsui_poems WHERE matched_poem_id IS NOT NULL AND edit_distance <= 4"
    ).fetchone()[0]
    match_rate = matched / total
    assert match_rate >= 0.90, f"Lvsui match rate {match_rate:.2%} < 90% gate"

    # All 49 volumes present with clean `...類` category names and exact 40/56-char raw_text
    vol_cnt = corpus_conn.execute("SELECT COUNT(DISTINCT volume) FROM lvsui_poems").fetchone()[0]
    assert vol_cnt == 49

    bad_raw = corpus_conn.execute(
        "SELECT COUNT(*) FROM lvsui_poems WHERE (meter = 5 AND LENGTH(raw_text) != 40) "
        "OR (meter = 7 AND LENGTH(raw_text) != 56)"
    ).fetchone()[0]
    assert bad_raw == 0, "All extracted Lvsui poems must have clean 40/56-char raw_text sliced from commentary"

    comment_cnt = corpus_conn.execute(
        "SELECT COUNT(*) FROM lvsui_poems WHERE LENGTH(fanghui_comment) > 0"
    ).fetchone()[0]
    assert comment_cnt >= 2000, f"Expected Fang Hui commentary on majority of poems, got {comment_cnt}"

    # Verify textual variants populated and specifically capture Cui Hao's 黃鶴樓 Siku variant (芳草 vs 春草)
    var_cnt = corpus_conn.execute("SELECT COUNT(*) FROM line_variants").fetchone()[0]
    assert var_cnt >= 1500, f"Expected rich Siku textual variants, got {var_cnt}"

    huanghelou_var = corpus_conn.execute(
        """
        SELECT lv.variant_text, lv.diff_positions, lv.source, l.norm_text
        FROM line_variants lv
        JOIN lines l ON l.line_id = lv.line_id
        WHERE lv.variant_text = '芳草萋萋鸚鵡洲'
        LIMIT 1
        """
    ).fetchone()
    assert huanghelou_var is not None, "Expected Siku variant '芳草萋萋鸚鵡洲' for Cui Hao's 黃鶴樓!"
    assert huanghelou_var["norm_text"] == "春草萋萋鸚鵡洲"
    assert huanghelou_var["source"] == "瀛奎律髓·卷01"
    assert json.loads(huanghelou_var["diff_positions"]) == [0]


def test_s1_readonly_store_contract_compatibility(corpus_conn: sqlite3.Connection) -> None:
    """Verify `corpus.sqlite` is cleanly readable via `?mode=ro` in DELETE journal mode (no -wal/-shm sidecars)."""
    mode = corpus_conn.execute("PRAGMA journal_mode;").fetchone()[0]
    assert str(mode).lower() == "delete"
    assert not Path(f"{CORPUS_DB_PATH}-wal").exists()
    assert not Path(f"{CORPUS_DB_PATH}-shm").exists()


def test_gitignore_excludes_external_and_processed_data() -> None:
    """§9 Compliance: verify `data/` (including academic models & corpora) is ignored by Git."""
    proc = subprocess.run(
        ["git", "-C", str(PROJECT_ROOT), "check-ignore", "data/external/BERT_CCPoem_v1", "data/processed/corpus.sqlite"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"data/ paths are not git-ignored: {proc.stderr}"


def test_issue8_bug1_bert_ccpoem_nested_flatten_and_strict_root_check(tmp_path: Path) -> None:
    """Issue #8 Bug 1: `ensure_bert_ccpoem` flattens `BERT_CCPoem_v1/BERT_CCPoem_v1/` + `__MACOSX/` and enforces root `config.json`."""
    import zipfile
    from scripts.download_assets import _normalize_bert_ccpoem_dir, ensure_bert_ccpoem

    # 1. In-place repair of already-extracted nested directory (`BERT_CCPoem_v1/BERT_CCPoem_v1/*` + `__MACOSX/`)
    target_dir = tmp_path / "BERT_CCPoem_v1"
    nested_dir = target_dir / "BERT_CCPoem_v1"
    macosx_dir = target_dir / "__MACOSX" / "BERT_CCPoem_v1"
    nested_dir.mkdir(parents=True)
    macosx_dir.mkdir(parents=True)

    (nested_dir / "config.json").write_text('{"hidden_size": 512}', encoding="utf-8")
    (nested_dir / "pytorch_model.bin").write_bytes(b"FAKE_WEIGHTS_BIN")
    (nested_dir / "vocab.txt").write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n春\n", encoding="utf-8")
    (macosx_dir / "._config.json").write_bytes(b"APPLEDOUBLE")
    (target_dir / ".DS_Store").write_bytes(b"DSSTORE")

    info = ensure_bert_ccpoem(target_dir, force=False)
    assert "vocab_sha256" in info and "config_sha256" in info
    assert (target_dir / "config.json").is_file()
    assert (target_dir / "pytorch_model.bin").is_file()
    assert (target_dir / "vocab.txt").is_file()
    assert not (target_dir / "__MACOSX").exists()
    assert not (target_dir / "BERT_CCPoem_v1").exists()

    # 2. Error-path closure: zip missing `config.json` MUST raise RuntimeError (no false-positive pass!)
    bad_root = tmp_path / "bad_case"
    bad_root.mkdir(parents=True)
    bad_target = bad_root / "BERT_CCPoem_v1"
    bad_zip = bad_root / "BERT_CCPoem_v1.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr("BERT_CCPoem_v1/vocab.txt", "[PAD]\n")
        zf.writestr("BERT_CCPoem_v1/pytorch_model.bin", "WEIGHTS")
        zf.writestr("__MACOSX/BERT_CCPoem_v1/._vocab.txt", "JUNK")

    with pytest.raises(RuntimeError, match="config.json"):
        ensure_bert_ccpoem(bad_target, force=False)

    # Non-existent dir is a safe no-op
    _normalize_bert_ccpoem_dir(tmp_path / "does_not_exist")


def test_issue8_bug2_quickstart_pure_ascii_launchers_and_compliance_gates(tmp_path: Path) -> None:
    """Issue #8 Bug 2 & Issue #7 Rec 5: `build_quickstart.py` emits 100% pure-ASCII launchers and rejects non-free files."""
    from scripts.build_quickstart import (
        assert_pure_ascii,
        render_quickstart_md,
        render_start_bat,
        render_start_sh,
        verify_bundle_compliance,
    )

    sh_txt = render_start_sh("0.4.0")
    bat_txt = render_start_bat("0.4.0")
    qs_md = render_quickstart_md("0.4.0")

    # Byte-level `<= 127` ASCII verification
    sh_bytes = assert_pure_ascii(sh_txt, label="start.sh")
    bat_bytes = assert_pure_ascii(bat_txt, label="start.bat")
    assert all(b <= 127 for b in sh_bytes)
    assert all(b <= 127 for b in bat_bytes)
    assert b"\r\n" in bat_bytes and b"cento.cli serve" in bat_bytes
    assert b"cento.cli serve" in sh_bytes

    # Non-ASCII must be rejected explicitly
    with pytest.raises(ValueError, match="non-ASCII"):
        assert_pure_ascii("echo 中文乱码", label="bad.bat")

    # QUICKSTART.md must document one-command C=40 activation and root `config.json` nested-dir troubleshooting
    assert "ensure_bert_ccpoem" in qs_md
    assert "export_ccpoem_int8_onnx" in qs_md
    assert "build_ccpoem_faiss_buckets" in qs_md
    assert "data/external/BERT_CCPoem_v1/" in qs_md
    assert "config.json" in qs_md

    # Compliance gate must pass on clean skeleton and reject any prohibited academic/AGPL/personal files
    bundle = tmp_path / "cento-v0.4.0-quickstart"
    (bundle / "web" / "dist").mkdir(parents=True)
    (bundle / "web" / "dist" / "index.html").write_text("<html></html>", encoding="utf-8")
    (bundle / "start.sh").write_bytes(sh_bytes)
    (bundle / "start.bat").write_bytes(bat_bytes)
    (bundle / "QUICKSTART.md").write_text(qs_md, encoding="utf-8")
    verify_bundle_compliance(bundle)

    prohibited_relpaths = [
        "data/external/BERT_CCPoem_v1/config.json",
        "data/processed/buckets/7_P_ccpoem_sq8.faiss",
        "data/processed/buckets/ccpoem_int8.onnx",
        "data/external/profile_sources/同义词词林扩展版.txt",
        "data/external/couplet-dataset/in.txt",
        "data/feedback/feedback.sqlite",
        "data/models/reranker_best.pt",
    ]
    for rel in prohibited_relpaths:
        bad_file = bundle / rel
        bad_file.parent.mkdir(parents=True, exist_ok=True)
        bad_file.write_bytes(b"PROHIBITED")
        try:
            with pytest.raises(RuntimeError, match="prohibited"):
                verify_bundle_compliance(bundle)
        finally:
            bad_file.unlink()


def test_issue8_bug3_du_mu_erratum_and_stable_line_id_278611(corpus_conn: sqlite3.Connection) -> None:
    """Issue #8 Bug 3: Du Mu's `湖南正初招李郢秀才` OCR typo `淺深情` is corrected to `淺深清` at invariant `line_id=278611`."""
    total_lines = corpus_conn.execute("SELECT COUNT(*) FROM lines").fetchone()[0]
    assert total_lines == 2_576_960, f"Corpus line count drifted from 2,576,960: got {total_lines}"

    row = corpus_conn.execute(
        """
        SELECT l.line_id, l.poem_id, l.couplet_idx, l.side, l.text, l.norm_text,
               p.dynasty, p.author, p.title, p.full_text
        FROM lines l
        JOIN poems p ON p.poem_id = l.poem_id
        WHERE l.line_id = 278611
        """
    ).fetchone()
    assert row is not None
    assert row["author"] == "杜牧"
    assert row["title"] == "湖南正初招李郢秀才"
    assert row["text"] == "一溪寒水淺深清"
    assert row["norm_text"] == "一溪寒水淺深清"
    assert "千里暮山重疊翠，一溪寒水淺深清。" in row["full_text"]
    assert "一溪寒水淺深情" not in row["full_text"]

    # Upper line `line_id=278610` remains `千里暮山重疊翠`
    up_row = corpus_conn.execute("SELECT norm_text FROM lines WHERE line_id = 278610").fetchone()
    assert up_row is not None and up_row["norm_text"] == "千里暮山重疊翠"

    # Variant table records the philological collation note
    var_row = corpus_conn.execute(
        "SELECT source, variant_text, diff_positions FROM line_variants WHERE line_id = 278611"
    ).fetchone()
    assert var_row is not None
    assert var_row["source"] == "全唐詩卷522校勘（底本訛作情）"
    assert var_row["variant_text"] == "一溪寒水淺深情"
    assert var_row["diff_positions"] == "[6]"
