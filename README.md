# legal-rag

**In plain terms:** This project downloads real court opinions from a free public legal database and lets you
ask questions about them in everyday language, like "How did courts treat expert testimony on causation?"
It finds the most relevant passages, has an AI write a short answer using only those passages, and labels each
sentence with the source it came from. If the answer isn't in the documents, it says so instead of guessing.
It also includes a scoring step that checks how often it finds the right passage and whether its answers stick
to the sources, so its accuracy can be measured rather than assumed.

## Technical overview

A small, measurable retrieval-augmented generation (RAG) pipeline over court opinions, built on Amazon Bedrock.
It covers every item in the requirement: AI-assisted coding, prompt design, RAG, embeddings and vector search,
and evaluating model output.

```
CourtListener API ──► docs.jsonl (sha256 per doc) ──► chunk + context header ──► Titan V2 embeddings
(optional: Textract OCR of scanned PDFs, page markers kept)                          │
                                                                                     ▼
question ──► BM25 ─┐                                                        index/ (chunks + vectors)
             dense ┴─► RRF fusion ──► Bedrock Rerank ──► Claude (cite [S#] or "Not found") ──► answer + sources
                                                                                     │
eval.py: recall@1 / recall@k / MRR for bm25 vs dense vs hybrid vs rerank + LLM-judge groundedness ◄┘
```

## Tonight's runbook (about 45 minutes)

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pytest -q                                   # 6 offline tests, no AWS needed

export AWS_REGION=us-east-1                 # your usual AWS profile/credentials
python check_aws.py                         # 1. preflight: which models can you call?
```

**If check_aws.py fails**, go to Bedrock console > **Model access** and enable *Titan Text Embeddings V2*,
the Claude models, and *Amazon Rerank 1.0* (in us-west-2). If Sonnet 5.5 isn't available on your account yet,
use `export CLAUDE_MODEL=anthropic.claude-sonnet-5`, which is open to all Bedrock customers.

```bash
# 2. data: free token at https://www.courtlistener.com/profile/api-token/
export COURTLISTENER_TOKEN=...
python fetch_data.py --n 30                 # ~1-2 min; medical-malpractice opinions by default
#   (Pennsylvania only:  --court pa   |   Third Circuit:  --court ca3)

python ingest.py                            # 3. chunk + embed (~1 min)
python ask.py "How did courts treat expert testimony on causation?"   # 4. try it

python eval.py --make-set 25                # 5. build the eval set, then open data/eval_set.jsonl
                                            #    and delete any bad questions (takes 5 min, and it's worth saying you did it)
python eval.py                              # 6. the comparison table
```

Optional upgrades if you have time:
- `python ingest.py --llm-context` uses contextual retrieval: Claude writes a one-line context for each chunk. Rerun `eval.py` to compare.
- `python ocr_textract.py scan.pdf` (with `TEXTRACT_BUCKET` set) OCRs a scanned PDF with page markers.

Screenshot the `eval.py` table. That table is your demo.

## Files

| File | What it shows |
|---|---|
| `fetch_data.py` | API ingestion with retry/backoff and a SHA-256 per document (chain-of-custody basics) |
| `ocr_textract.py` | Async Textract through S3, keeping page numbers so citations can point to a page |
| `core.py` | Paragraph-aware chunking, a tokenizer that keeps `§ 1983` and `F.3d` intact, RRF, metrics (unit-tested) |
| `ingest.py` | Contextual chunk headers (metadata, or an LLM-written one), Titan V2 embeddings (1024-d, normalized) |
| `retrieve.py` | Four retrieval modes; the reranker falls back to hybrid search if it's unavailable |
| `ask.py` | Grounded prompt: every sentence cited `[S#]`, an exact "Not found in the provided record." phrase, no outside facts |
| `eval.py` | Synthetic gold set plus unanswerable questions; retrieval metrics and an LLM judge (correct / grounded / citations valid) |
| `check_aws.py` | Preflight check of credentials and model access |

## Talking points

1. **Why hybrid search:** legal queries are full of exact identifiers (case numbers, statutes, Bates numbers,
   drug names) that dense embeddings blur. BM25 catches those, embeddings catch paraphrase, and RRF merges the two
   by rank, so there are no scores to calibrate. *Point at the table.*
2. **Why measure:** "It seems to work" isn't acceptable when a wrong citation can embarrass a partner.
   Every change (chunk size, context headers, reranker, model) gets re-scored against the same set.
3. **Prompt design for legal work:** answers are restricted to the provided sources, every sentence carries a citation,
   and refusal is an exact phrase so it can be tested automatically. The unanswerable questions check that the model
   doesn't hallucinate a settlement amount.
4. **Honest limits:** the gold set is LLM-generated and hand-checked, and the LLM judge can be wrong, so I'd calibrate
   it against paralegal grading of about 50 answers. Synthetic questions also favor the chunk they came from, so I'd add
   real attorney questions next.
5. **Production path on AWS:** S3 event → Lambda/Step Functions (Textract) → embeddings into Aurora Postgres +
   pgvector (current release 0.8.7, which patched an IVFFlat CVE) or OpenSearch for native hybrid search. Run it in the
   firm's own AWS account with KMS and per-matter IAM, and log every Bedrock invocation to CloudWatch/CloudTrail for an
   audit trail. Bedrock Knowledge Bases is the managed shortcut. I built this by hand to understand and measure each layer.
6. **AI-assisted coding:** I built this with an AI pair programmer in an evening. I reviewed every line,
   unit-tested the pure logic, and smoke-tested the full pipeline with stubbed AWS calls before it touched real
   services. That's the discipline I'd set for the team.

*Why AWS rather than Google Cloud:* Bedrock puts embeddings, the reranker and Claude behind one SDK and one IAM
model, and it's where a firm-hosted, HIPAA-eligible deployment would most likely live. Vertex AI RAG Engine
is the closest Google Cloud equivalent.
