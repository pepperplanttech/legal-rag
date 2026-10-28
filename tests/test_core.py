import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core import chunk_text, reciprocal_rank, recall_at_k, rrf, strip_html, tokenize


def test_chunks_respect_size_and_cover_text():
    text = "\n\n".join(f"Paragraph {i} " + "word " * 50 for i in range(30))
    chunks = chunk_text(text, size=500, overlap=100)
    assert all(len(c) <= 500 + 2 for c in chunks)
    assert "Paragraph 0" in chunks[0] and "Paragraph 29" in chunks[-1]


def test_giant_paragraph_is_split():
    chunks = chunk_text("x" * 3000, size=1000, overlap=100)
    assert len(chunks) >= 3 and all(len(c) <= 1000 for c in chunks)


def test_tokenize_keeps_legal_identifiers():
    toks = tokenize("Claims under 42 U.S.C. § 1983 and 550 F.3d 1201 were dismissed")
    assert "1983" in toks and "f.3d" in toks and "u.s.c" in toks
    assert "and" not in toks


def test_rrf_rewards_agreement():
    fused = [d for d, _ in rrf([[1, 2, 3], [3, 1, 4]])]
    assert fused[0] == 1 and fused[1] == 3  # in both lists, near the top


def test_metrics():
    assert recall_at_k(["a", "b", "c"], {"b"}, 1) == 0.0
    assert recall_at_k(["a", "b", "c"], {"b"}, 2) == 1.0
    assert reciprocal_rank(["a", "b"], {"b"}) == 0.5
    assert reciprocal_rank(["a"], {"z"}) == 0.0


def test_strip_html():
    assert strip_html("<p>Held:&nbsp;<b>affirmed</b></p>") == "Held: affirmed"
