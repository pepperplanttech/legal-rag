"""Evaluation harness -- the part that wins the interview.

Step 1 (once):  python eval.py --make-set 30
   Claude writes one question per randomly sampled chunk -> data/eval_set.jsonl
   (synthetic gold set; hand-check ~10 of them and fix/delete bad ones -- say so in the interview).
   Includes a few deliberately unanswerable questions to test "Not found" behavior.

Step 2:         python eval.py
   Retrieval metrics (recall@k, MRR) for bm25 / dense / hybrid / rerank, then an LLM judge
   scores answer groundedness + citation correctness on the rerank pipeline.
"""
import argparse
import json
import os
import random

import numpy as np

import config
from ask import answer
from aws_clients import claude, embed_one, parse_json
from core import recall_at_k, reciprocal_rank
from retrieve import Retriever

EVAL_PATH = os.path.join(config.DATA_DIR, "eval_set.jsonl")

GEN_PROMPT = """Here is a passage from a court opinion ({title}).
<passage>
{text}
</passage>
Write ONE specific question a litigator might ask that this passage answers, using wording that does NOT copy
the passage verbatim (paraphrase key terms). Also give the short correct answer.
Return JSON: {{"question": "...", "answer": "..."}}"""

UNANSWERABLE = [
    "What was the plaintiff's blood alcohol content at the time of the accident?",
    "Which insurance carrier issued the defendant hospital's malpractice policy?",
    "What settlement amount did the parties agree to in mediation?",
]

JUDGE_PROMPT = """You are grading a legal research assistant.
Question: {q}
Reference answer: {ref}
Sources given to the assistant:
{sources}

Assistant answer:
{ans}

Grade strictly. Return JSON:
{{"correct": 0 or 1,            // matches the reference (or correctly says not found when reference is NOT_FOUND)
  "grounded": 0 or 1,           // every claim is supported by the cited sources; no outside facts
  "citations_valid": 0 or 1,    // every [S#] cited actually supports the sentence it's attached to
  "note": "one short sentence"}}"""


def make_set(n: int):
    r = Retriever()
    random.seed(7)
    sample = random.sample([c for c in r.chunks if len(c["text"]) > 600], n)
    with open(EVAL_PATH, "w") as f:
        for c in sample:
            try:
                qa = parse_json(claude(GEN_PROMPT.format(title=c["title"], text=c["text"]),
                                       model=config.CLAUDE_FAST_MODEL, max_tokens=300))
            except Exception as e:
                print("skip:", e)
                continue
            f.write(json.dumps({"question": qa["question"], "answer": qa["answer"],
                                "relevant": [c["chunk_id"]]}) + "\n")
            print("+", qa["question"])
        for q in UNANSWERABLE:
            f.write(json.dumps({"question": q, "answer": "NOT_FOUND", "relevant": []}) + "\n")
    print(f"Wrote {EVAL_PATH}. Hand-review it before trusting the numbers.")


def run_eval(k: int, judge_n: int):
    r = Retriever()
    items = [json.loads(l) for l in open(EVAL_PATH)]
    answerable = [it for it in items if it["relevant"]]

    # Embed each query once and reuse across dense/hybrid.
    qvecs = {it["question"]: np.array(embed_one(it["question"]), dtype=np.float32) for it in answerable}
    orig_dense = r._dense
    r._dense = lambda q, n, qvec=None: orig_dense(q, n, qvecs.get(q))

    print(f"\nRetrieval over {len(answerable)} answerable questions (k={k})")
    print(f"{'mode':<8} {'recall@1':>9} {'recall@' + str(k):>9} {'MRR':>7}")
    for mode in ["bm25", "dense", "hybrid", "rerank"]:
        r1, rk, mrr = [], [], []
        for it in answerable:
            ids = [h["chunk_id"] for h in r.search(it["question"], k=k, mode=mode)]
            rel = set(it["relevant"])
            r1.append(recall_at_k(ids, rel, 1))
            rk.append(recall_at_k(ids, rel, k))
            mrr.append(reciprocal_rank(ids, rel))
        print(f"{mode:<8} {np.mean(r1):>9.2f} {np.mean(rk):>9.2f} {np.mean(mrr):>7.2f}")

    # Answer quality (LLM-as-judge) on a subset + all unanswerable questions
    subset = answerable[:judge_n] + [it for it in items if not it["relevant"]]
    scores = {"correct": [], "grounded": [], "citations_valid": []}
    print(f"\nJudging {len(subset)} answers (rerank pipeline, judge={config.CLAUDE_FAST_MODEL})")
    for it in subset:
        ans, hits = answer(it["question"], r, mode="rerank")
        sources = "\n".join(f"[S{i}] {h['text'][:1500]}" for i, h in enumerate(hits, start=1))
        try:
            g = parse_json(claude(JUDGE_PROMPT.format(q=it["question"], ref=it["answer"], sources=sources, ans=ans),
                                  model=config.CLAUDE_FAST_MODEL, max_tokens=300))
        except Exception as e:
            print("judge failed:", e)
            continue
        for key in scores:
            scores[key].append(int(g.get(key, 0)))
        flag = "" if all(int(g.get(x, 0)) for x in scores) else "  <-- review"
        print(f"- {it['question'][:70]}... {g}{flag}")

    print("\nAnswer quality:")
    for key, vals in scores.items():
        print(f"  {key:<16} {np.mean(vals):.2f}  (n={len(vals)})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-set", type=int, default=0, metavar="N")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--judge", type=int, default=10, help="how many answerable questions to judge")
    args = ap.parse_args()
    if args.make_set:
        make_set(args.make_set)
    else:
        run_eval(args.k, args.judge)


if __name__ == "__main__":
    main()
