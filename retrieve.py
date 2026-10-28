"""Retriever with four modes so you can compare them in the eval:
  bm25    keyword only
  dense   embeddings only
  hybrid  BM25 + dense fused with Reciprocal Rank Fusion
  rerank  hybrid candidates re-scored by a Bedrock cross-encoder reranker
"""
import json
import os

import numpy as np
from rank_bm25 import BM25Okapi

import config
from core import rrf, tokenize


class Retriever:
    def __init__(self, index_dir: str = config.INDEX_DIR):
        self.chunks = [json.loads(l) for l in open(os.path.join(index_dir, "chunks.jsonl"))]
        self.vecs = np.load(os.path.join(index_dir, "embeddings.npy"))
        self.bm25 = BM25Okapi([tokenize(c["indexed_text"]) for c in self.chunks])

    def _bm25(self, q: str, n: int) -> list[int]:
        return list(np.argsort(-self.bm25.get_scores(tokenize(q)))[:n])

    def _dense(self, q: str, n: int, qvec=None) -> list[int]:
        if qvec is None:
            from aws_clients import embed_one
            qvec = np.array(embed_one(q), dtype=np.float32)
        return list(np.argsort(-(self.vecs @ qvec))[:n])  # vectors are normalized -> dot = cosine

    def search(self, q: str, k: int = 8, mode: str = "rerank", candidates: int = 40) -> list[dict]:
        if mode == "bm25":
            idx = self._bm25(q, k)
        elif mode == "dense":
            idx = self._dense(q, k)
        else:
            fused = [i for i, _ in rrf([self._bm25(q, candidates), self._dense(q, candidates)])]
            if mode == "hybrid":
                idx = fused[:k]
            else:
                from aws_clients import rerank
                pool = fused[:candidates]
                try:
                    order = rerank(q, [self.chunks[i]["indexed_text"] for i in pool], k)
                    idx = [pool[i] for i, _ in order]
                except Exception as e:  # reranker not enabled/available in region -> degrade gracefully
                    if not getattr(self, "_warned", False):
                        print(f"[rerank unavailable ({e.__class__.__name__}: {str(e)[:120]}); falling back to hybrid]")
                        self._warned = True
                    idx = fused[:k]
        return [self.chunks[int(i)] for i in idx]
