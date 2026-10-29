# legal-rag

Interview demo: a measurable RAG pipeline over CourtListener court opinions on Amazon Bedrock.
See README.md for the plain-English summary, runbook, and talking points.

## Pipeline
fetch_data.py (CourtListener v4) -> data/docs.jsonl -> ingest.py (chunk + context header + Titan V2 embeddings)
-> index/ -> retrieve.py (bm25 | dense | hybrid RRF | rerank) -> ask.py (Claude answers citing [S#]) -> eval.py

## Commands
- Tests (offline, no AWS): `pytest -q`
- Preflight AWS/model access: `python check_aws.py`
- Fetch data: `python fetch_data.py --n 30` (needs COURTLISTENER_TOKEN)
- Build index: `python ingest.py` (or `--llm-context` for contextual retrieval)
- Ask: `python ask.py "question"` (`--mode bm25|dense|hybrid|rerank`)
- Eval: `python eval.py --make-set 25`, then `python eval.py`

## Conventions
- All config lives in config.py and is overridable by env vars (AWS_REGION, CLAUDE_MODEL, RERANK_REGION, ...).
- Claude is called through `AnthropicBedrockMantle` (Bedrock Messages API endpoint), model IDs like `anthropic.claude-sonnet-5-5`.
- core.py stays pure Python with no AWS imports, so it remains unit-testable; add a test in tests/ for any change there.
- AWS calls go through aws_clients.py only.
- Every answer must keep source provenance (chunk_id, case, court, date, URL); never drop it in refactors.
- data/ and index/ are generated and gitignored.
