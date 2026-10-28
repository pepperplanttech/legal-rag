"""Ask a question; get a grounded answer with chunk-level citations.

Usage:  python ask.py "What standard did the court apply to the expert's causation testimony?"
        python ask.py --mode hybrid "..."
"""
import argparse

from aws_clients import claude
from retrieve import Retriever

SYSTEM = """You are a litigation research assistant. Answer ONLY from the numbered sources provided.
Rules:
- Every factual sentence must end with a citation like [S2] or [S1][S4].
- If the sources do not contain the answer, say exactly: "Not found in the provided record." Do not guess.
- Quote sparingly; prefer precise paraphrase. Note conflicting sources explicitly.
- Never cite a case or fact that is not in the sources."""


def build_prompt(question: str, hits: list[dict]) -> str:
    blocks = []
    for i, h in enumerate(hits, start=1):
        blocks.append(f"<source id=\"S{i}\" case=\"{h['title']}\" court=\"{h['court']}\" "
                      f"date=\"{h['date']}\" chunk=\"{h['chunk_id']}\">\n{h['text']}\n</source>")
    return "\n\n".join(blocks) + f"\n\nQuestion: {question}"


def answer(question: str, retriever: Retriever, mode: str = "rerank", k: int = 6):
    hits = retriever.search(question, k=k, mode=mode)
    return claude(build_prompt(question, hits), system=SYSTEM), hits


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("question")
    ap.add_argument("--mode", default="rerank", choices=["bm25", "dense", "hybrid", "rerank"])
    ap.add_argument("-k", type=int, default=6)
    args = ap.parse_args()

    text, hits = answer(args.question, Retriever(), args.mode, args.k)
    print("\n" + text + "\n\nSources:")
    for i, h in enumerate(hits, start=1):
        print(f"  [S{i}] {h['title']} ({h['court']} {h['date']}) {h['chunk_id']}\n       {h['url']}")


if __name__ == "__main__":
    main()
