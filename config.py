"""Central config. Override anything with environment variables."""
import os

AWS_REGION = os.getenv("AWS_REGION", "us-east-1")

# Claude on Bedrock (Messages API endpoint via AnthropicBedrockMantle).
# If Sonnet 5.5 isn't enabled on your account yet, set CLAUDE_MODEL=anthropic.claude-sonnet-5 (open access).
CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "anthropic.claude-sonnet-5-5")
CLAUDE_FAST_MODEL = os.getenv("CLAUDE_FAST_MODEL", "anthropic.claude-haiku-4-5")  # used for eval-set generation + judging

# Embeddings
EMBED_MODEL = os.getenv("EMBED_MODEL", "amazon.titan-embed-text-v2:0")
EMBED_DIM = int(os.getenv("EMBED_DIM", "1024"))

# Reranker. amazon.rerank-v1:0 is not offered in every region (us-west-2 is safe).
RERANK_MODEL = os.getenv("RERANK_MODEL", "amazon.rerank-v1:0")
RERANK_REGION = os.getenv("RERANK_REGION", "us-west-2")

# CourtListener (free token: https://www.courtlistener.com/profile/api-token/)
COURTLISTENER_TOKEN = os.getenv("COURTLISTENER_TOKEN", "")

# Textract async OCR needs an S3 bucket you own
TEXTRACT_BUCKET = os.getenv("TEXTRACT_BUCKET", "")

DATA_DIR = os.getenv("DATA_DIR", "data")
INDEX_DIR = os.getenv("INDEX_DIR", "index")

CHUNK_CHARS = 1200
CHUNK_OVERLAP = 200
