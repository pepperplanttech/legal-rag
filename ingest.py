"""Chunk documents, add a context header to every chunk, embed, and save the index.

Contextual retrieval: each chunk is prefixed with where it came from (case, court, date) before
embedding/BM25. Use --llm-context to have Claude write a 1-sentence situating summary instead
(Anthropic's contextual-retrieval technique; costs one cheap call per chunk).

Usage:  python ingest.py            # metadata headers (fast, free)
        python ingest.py --llm-context
"""
import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import config
from aws_clients import claude, embed_many
from core import chunk_text

CONTEXT_PROMPT = """<document>
{doc}
</document>
Here is a chunk from that document:
<chunk>
{chunk}
</chunk>
Write ONE short sentence that situates this chunk within the overall document (case, issue, which part of the opinion) to improve search retrieval. Reply with only the sentence."""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--llm-context", action="store_true")
    args = ap.parse_args()

    docs = [json.loads(l) for l in open(os.path.join(config.DATA_DIR, "docs.jsonl"))]
    chunks = []
    for d in docs:
        for i, c in enumerate(chunk_text(d["text"], config.CHUNK_CHARS, config.CHUNK_OVERLAP)):
            chunks.append({
                "chunk_id": f"{d['doc_id']}#{i}",
                "doc_id": d["doc_id"],
                "title": d["title"], "court": d["court"], "date": d["date"], "url": d["url"],
                "text": c,
            })
    print(f"{len(docs)} docs -> {len(chunks)} chunks")

    if args.llm_context:
        doc_by_id = {d["doc_id"]: d["text"][:20000] for d in docs}

        def ctx(c):
            return claude(CONTEXT_PROMPT.format(doc=doc_by_id[c["doc_id"]], chunk=c["text"]),
                          model=config.CLAUDE_FAST_MODEL, max_tokens=100).strip()

        with ThreadPoolExecutor(6) as pool:
            for c, s in zip(chunks, pool.map(ctx, chunks)):
                c["context"] = s
    else:
        for c in chunks:
            c["context"] = f"From {c['title']} ({c['court']}, {c['date']})."

    for c in chunks:
        c["indexed_text"] = f"{c['context']}\n\n{c['text']}"

    print("Embedding with", config.EMBED_MODEL, "...")
    vecs = embed_many([c["indexed_text"] for c in chunks])

    os.makedirs(config.INDEX_DIR, exist_ok=True)
    with open(os.path.join(config.INDEX_DIR, "chunks.jsonl"), "w") as f:
        for c in chunks:
            f.write(json.dumps(c) + "\n")
    np.save(os.path.join(config.INDEX_DIR, "embeddings.npy"), vecs)
    print(f"Index written to {config.INDEX_DIR}/ ({vecs.shape})")


if __name__ == "__main__":
    main()
