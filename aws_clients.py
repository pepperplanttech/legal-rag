"""Thin wrappers around Bedrock: Titan embeddings, Bedrock Rerank, and Claude (Messages API endpoint)."""
import json
import re
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import boto3
import numpy as np
from anthropic import AnthropicBedrockMantle

import config


@lru_cache
def _runtime():
    return boto3.client("bedrock-runtime", region_name=config.AWS_REGION)


@lru_cache
def _agent_runtime():
    return boto3.client("bedrock-agent-runtime", region_name=config.RERANK_REGION)


@lru_cache
def claude_client():
    if config.LLM_PROVIDER == "anthropic":
        from anthropic import Anthropic
        return Anthropic()  # reads ANTHROPIC_API_KEY
    return AnthropicBedrockMantle(aws_region=config.AWS_REGION)


def embed_one(text: str) -> list[float]:
    body = json.dumps({"inputText": text[:30000], "dimensions": config.EMBED_DIM, "normalize": True})
    resp = _runtime().invoke_model(modelId=config.EMBED_MODEL, body=body)
    return json.loads(resp["body"].read())["embedding"]


def embed_many(texts: list[str], workers: int = 8) -> np.ndarray:
    with ThreadPoolExecutor(workers) as pool:
        vecs = list(pool.map(embed_one, texts))
    return np.array(vecs, dtype=np.float32)


def rerank(query: str, docs: list[str], top_n: int) -> list[tuple[int, float]]:
    """Returns [(index_into_docs, relevance_score)] best-first."""
    model_arn = f"arn:aws:bedrock:{config.RERANK_REGION}::foundation-model/{config.RERANK_MODEL}"
    resp = _agent_runtime().rerank(
        queries=[{"type": "TEXT", "textQuery": {"text": query}}],
        sources=[
            {"type": "INLINE", "inlineDocumentSource": {"type": "TEXT", "textDocument": {"text": d[:2000]}}}
            for d in docs
        ],
        rerankingConfiguration={
            "type": "BEDROCK_RERANKING_MODEL",
            "bedrockRerankingConfiguration": {
                "numberOfResults": min(top_n, len(docs)),
                "modelConfiguration": {"modelArn": model_arn},
            },
        },
    )
    return [(r["index"], r["relevanceScore"]) for r in resp["results"]]


def _converse(prompt: str, system: str, model: str, max_tokens: int) -> str:
    kwargs = dict(modelId=model,
                  messages=[{"role": "user", "content": [{"text": prompt}]}],
                  inferenceConfig={"maxTokens": max_tokens, "temperature": 0})
    if system:
        kwargs["system"] = [{"text": system}]
    resp = _runtime().converse(**kwargs)
    return "".join(b.get("text", "") for b in resp["output"]["message"]["content"])


def claude(prompt: str, system: str = "", model: str | None = None, max_tokens: int = 1500) -> str:
    """Calls the configured LLM (Claude via Bedrock or Anthropic API, or any model via Bedrock Converse)."""
    if config.LLM_PROVIDER == "converse":
        return _converse(prompt, system, model or config.CLAUDE_MODEL, max_tokens)
    kwargs = dict(
        model=model or config.CLAUDE_MODEL,
        max_tokens=max_tokens,
        messages=[{"role": "user", "content": prompt}],
    )
    if system:
        kwargs["system"] = system
    msg = claude_client().messages.create(**kwargs)
    return "".join(b.text for b in msg.content if b.type == "text")


def parse_json(text: str):
    """Pull the first JSON object/array out of a model response."""
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1)
    start = min([i for i in (text.find("{"), text.find("[")) if i != -1], default=-1)
    if start == -1:
        raise ValueError(f"No JSON in: {text[:200]}")
    return json.loads(text[start:text.rfind("}" if text[start] == "{" else "]") + 1])
