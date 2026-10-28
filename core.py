"""Pure-Python logic (no AWS): chunking, BM25 tokenization, RRF fusion, retrieval metrics.
Kept separate so it can be unit-tested offline."""
import re
from typing import Iterable


def strip_html(html: str) -> str:
    text = re.sub(r"<(script|style)[^>]*>.*?</\1>", " ", html, flags=re.S | re.I)
    text = re.sub(r"<br\s*/?>|</p>", "\n", text, flags=re.I)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"&nbsp;", " ", text)
    text = re.sub(r"&amp;", "&", text)
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n\s*\n+", "\n\n", text).strip()


def chunk_text(text: str, size: int = 1200, overlap: int = 200) -> list[str]:
    """Paragraph-aware chunking: pack paragraphs up to `size` chars, carry `overlap` chars forward.
    Paragraph boundaries matter for legal text (holdings, numbered findings)."""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks, cur = [], ""
    for p in paras:
        while len(p) > size:  # hard-split giant paragraphs
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(p[:size])
            p = p[size - overlap:]
        if len(cur) + len(p) + 2 <= size:
            cur = f"{cur}\n\n{p}" if cur else p
        else:
            if cur:
                chunks.append(cur)
            tail = cur[-overlap:] if cur else ""
            cur = f"{tail}\n\n{p}" if tail else p
    if cur:
        chunks.append(cur)
    return chunks


_TOKEN = re.compile(r"[a-z0-9]+(?:[.\-§][a-z0-9]+)*")
_STOP = set("the a an of to and or in on for is was be by with as at that this it from are were".split())


def tokenize(text: str) -> list[str]:
    """Keeps tokens like '42-u.s.c', '1983', '§1983', 'f.3d' intact -- exact legal identifiers
    are exactly where dense embeddings fail and BM25 earns its place."""
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


def rrf(rankings: Iterable[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion: score(d) = sum 1/(k + rank). Rank-based, so no score normalization needed."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, doc in enumerate(ranking, start=1):
            scores[doc] = scores.get(doc, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    for i, doc in enumerate(retrieved, start=1):
        if doc in relevant:
            return 1.0 / i
    return 0.0
