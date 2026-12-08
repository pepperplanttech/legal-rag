"""Central config. Override anything with environment variables or a .env file (see .env.example)."""
import os
from pathlib import Path

from dotenv import dotenv_values

# Load .env next to this file. Real environment variables win, and blank entries are skipped
# so an unfilled `KEY=` line falls back to the default below instead of becoming "".
for _k, _v in dotenv_values(Path(__file__).with_name(".env")).items():
    if _v and _k not in os.environ:
        os.environ[_k] = _v

AWS_REGION = os.getenv("AWS_REGION", "us-east-1")

# Claude on Bedrock (Messages API endpoint via AnthropicBedrockMantle).
# If Sonnet 5.5 isn't enabled on your account yet, set CLAUDE_MODEL=anthropic.claude-sonnet-5 (open access).
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "anthropic.claude-sonnet-5-5")
CLAUDE_FAST_MODEL = os.getenv("CLAUDE_FAST_MODEL", "anthropic.claude-haiku-4-5")  # used for eval-set generation + judging

# Fallback: LLM_PROVIDER=anthropic calls Claude through the Anthropic API (needs ANTHROPIC_API_KEY) instead of Bedrock.
# Embeddings and rerank still use Bedrock. Use API model IDs then, e.g. claude-sonnet-5-5 / claude-haiku-5-5.
# LLM_PROVIDER=converse uses Bedrock's Converse API with any Bedrock chat model (default: Amazon Nova 2 Lite),
# which needs no Anthropic use-case form.
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "bedrock")
if LLM_PROVIDER == "converse":
    CLAUDE_MODEL = os.getenv("LLM_MODEL", "us.amazon.nova-2-lite-v1:0")
    CLAUDE_FAST_MODEL = os.getenv("LLM_FAST_MODEL", CLAUDE_MODEL)

# Embeddings
EMBED_MODEL = os.getenv("EMBED_MODEL", "amazon.titan-embed-text-v2:0")
EMBED_DIM = int(os.getenv("EMBED_DIM", "1024"))

# Reranker. amazon.rerank-v1:0 is not offered in every region (us-west-2 is safe).
RERANK_MODEL = os.getenv("RERANK_MODEL", "amazon.rerank-v1:0")
RERANK_REGION = os.getenv("RERANK_REGION", "us-west-2")

# CourtListener (free token: https://www.courtlistener.com/profile/api-token/)
COURTLISTENER_TOKEN = os.getenv("COURTLISTENER_TOKEN", "")
# Seconds between CourtListener requests. The API reports 5/min for this token; 13s leaves margin over 12s.
COURTLISTENER_MIN_INTERVAL = float(os.getenv("COURTLISTENER_MIN_INTERVAL", "13"))

# Textract async OCR needs an S3 bucket you own
TEXTRACT_BUCKET = os.getenv("TEXTRACT_BUCKET", "")

# Web frontend: the API (api.py) checks requests against this Secrets Manager secret
SITE_PASSWORD_SECRET = os.getenv("SITE_PASSWORD_SECRET", "legal-rag/site-password")

DATA_DIR = os.getenv("DATA_DIR", "data")
INDEX_DIR = os.getenv("INDEX_DIR", "index")

CHUNK_CHARS = 1200
CHUNK_OVERLAP = 200
