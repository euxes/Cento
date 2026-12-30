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
