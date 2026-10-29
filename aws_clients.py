"""Thin wrappers around Bedrock (Titan embeddings, Bedrock Rerank, Claude via the Messages API endpoint)
and Secrets Manager (the web frontend's password)."""
import json
import re
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache

import hashlib
import os
import threading
import time

import boto3
import numpy as np
from botocore.config import Config as BotoConfig
from botocore.exceptions import ClientError
from anthropic import AnthropicBedrockMantle

import config


_RETRY = BotoConfig(retries={"max_attempts": 10, "mode": "adaptive"})  # adaptive = client-side rate limiting


@lru_cache
def _runtime():
    return boto3.client("bedrock-runtime", region_name=config.AWS_REGION, config=_RETRY)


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
    for attempt in range(8):  # extra backoff on top of boto's retries for low new-account quotas
        try:
            resp = _runtime().invoke_model(modelId=config.EMBED_MODEL, body=body)
            return json.loads(resp["body"].read())["embedding"]
        except ClientError as e:
            if e.response["Error"]["Code"] != "ThrottlingException" or attempt == 7:
                raise
            time.sleep(min(60, 2 ** attempt))


_CACHE_PATH = os.path.join(config.INDEX_DIR, "embed_cache.jsonl")
_cache_lock = threading.Lock()


def _load_cache() -> dict:
    cache = {}
    if os.path.exists(_CACHE_PATH):
        for line in open(_CACHE_PATH):
            try:
                row = json.loads(line)
                cache[row["h"]] = row["v"]
            except (json.JSONDecodeError, KeyError):
                pass  # partial line from an interrupted run
    return cache


def embed_many(texts: list[str], workers: int | None = None) -> np.ndarray:
    """Embeds with a disk cache: an interrupted run resumes where it stopped and never re-pays for a chunk.
    Default concurrency is 2 (EMBED_WORKERS env var) to stay under new-account Bedrock quotas."""
    workers = workers or int(os.getenv("EMBED_WORKERS", "2"))
    os.makedirs(config.INDEX_DIR, exist_ok=True)
    key = lambda t: hashlib.sha256(f"{config.EMBED_MODEL}|{config.EMBED_DIM}|{t}".encode()).hexdigest()
    cache = _load_cache()
    todo = [t for t in dict.fromkeys(texts) if key(t) not in cache]
    print(f"  {len(texts) - len(todo)} cached, {len(todo)} to embed (workers={workers})")
    done = 0
    with open(_CACHE_PATH, "a") as f:
        def work(t):
            nonlocal done
            v = embed_one(t)
            with _cache_lock:
                f.write(json.dumps({"h": key(t), "v": v}) + "\n")
                f.flush()
                cache[key(t)] = v
                done += 1
                if done % 100 == 0 or done == len(todo):
                    print(f"  embedded {done}/{len(todo)}")
        with ThreadPoolExecutor(workers) as pool:
            list(pool.map(work, todo))
    return np.array([cache[key(t)] for t in texts], dtype=np.float32)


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


_secret_cache = {"value": None, "at": 0.0}


def site_password(ttl: float = 300) -> str:
    """The frontend password from Secrets Manager (AWSCURRENT), cached for `ttl` seconds
    so a warm Lambda picks up a rotated password without a redeploy."""
    if _secret_cache["value"] is None or time.time() - _secret_cache["at"] > ttl:
        sm = boto3.client("secretsmanager", region_name=config.AWS_REGION)
        _secret_cache["value"] = sm.get_secret_value(SecretId=config.SITE_PASSWORD_SECRET)["SecretString"]
        _secret_cache["at"] = time.time()
    return _secret_cache["value"]


def parse_json(text: str):
    """Pull the first JSON object/array out of a model response."""
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if m:
        text = m.group(1)
    start = min([i for i in (text.find("{"), text.find("[")) if i != -1], default=-1)
    if start == -1:
        raise ValueError(f"No JSON in: {text[:200]}")
    return json.loads(text[start:text.rfind("}" if text[start] == "{" else "]") + 1])
