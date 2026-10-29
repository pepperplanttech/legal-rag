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

cp .env.example .env                        # fill in AWS_REGION etc.; or keep using `export`, which wins over .env
python check_aws.py                         # 1. preflight: which models can you call?
```

**If check_aws.py fails**, go to Bedrock console > **Model access** and enable *Titan Text Embeddings V2*,
the Claude models, and *Amazon Rerank 1.0* (in us-west-2). If Sonnet 5.5 isn't available on your account yet,
set `CLAUDE_MODEL=anthropic.claude-sonnet-5` in `.env`, which is open to all Bedrock customers.

```bash
# 2. data: free token at https://www.courtlistener.com/profile/api-token/
# set COURTLISTENER_TOKEN=... in .env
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
