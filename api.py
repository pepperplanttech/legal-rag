"""HTTP API for the web frontend, run as an AWS Lambda behind CloudFront (Lambda function URL, payload v2).

  POST /api/auth   -> {"ok": true} if the x-site-password header is right
  POST /api/ask    {"question": "...", "mode": "rerank"} -> {"answer": "...", "sources": [...]}

Every request must carry x-site-password; it is checked against Secrets Manager (see config.SITE_PASSWORD_SECRET).

Local smoke test (real Bedrock + Secrets Manager calls, no Lambda needed):
  python api.py "How did courts treat expert testimony on causation?" --mode rerank
"""
import argparse
import base64
import hmac
import json
import time

from ask import answer
from aws_clients import site_password
from retrieve import Retriever

MODES = ("rerank", "hybrid", "dense", "bm25")
MAX_QUESTION_CHARS = 1000
# Provenance the frontend shows for every source; never drop these.
SOURCE_FIELDS = ("chunk_id", "title", "court", "date", "url", "text")

_retriever = None


def get_retriever() -> Retriever:
    """Built once per Lambda container (cold start), then reused across requests."""
    global _retriever
    if _retriever is None:
        _retriever = Retriever()
    return _retriever


def _resp(status: int, body: dict) -> dict:
    return {"statusCode": status,
            "headers": {"content-type": "application/json", "cache-control": "no-store"},
            "body": json.dumps(body)}


def _authorized(headers: dict) -> bool:
    given = headers.get("x-site-password", "")
    return bool(given) and hmac.compare_digest(given.encode(), site_password().encode())


def _json_body(event: dict) -> dict:
    raw = event.get("body") or "{}"
    if event.get("isBase64Encoded"):
        raw = base64.b64decode(raw).decode()
    body = json.loads(raw)
    if not isinstance(body, dict):
        raise ValueError("body must be a JSON object")
    return body


def handler(event: dict, context=None) -> dict:
    http = event.get("requestContext", {}).get("http", {})
    method, path = http.get("method", ""), event.get("rawPath", "")
    headers = {k.lower(): v for k, v in (event.get("headers") or {}).items()}

    if method != "POST":
        return _resp(405, {"error": "Use POST."})
    if not _authorized(headers):
        time.sleep(1)  # slows down password guessing
        return _resp(401, {"error": "Wrong password."})
    if path == "/api/auth":
        return _resp(200, {"ok": True})
    if path != "/api/ask":
        return _resp(404, {"error": "Not found."})

    try:
        body = _json_body(event)
    except (ValueError, UnicodeDecodeError):
        return _resp(400, {"error": "Invalid JSON body."})
    question = str(body.get("question", "")).strip()
    mode = body.get("mode", "rerank")
    if not question or len(question) > MAX_QUESTION_CHARS:
        return _resp(400, {"error": f"Question must be 1-{MAX_QUESTION_CHARS} characters."})
    if mode not in MODES:
        return _resp(400, {"error": f"mode must be one of {', '.join(MODES)}."})

    try:
        text, hits = answer(question, get_retriever(), mode)
    except Exception as e:  # surface a clean error to the page; details go to CloudWatch
        print(f"[ask failed] {e.__class__.__name__}: {e}")
        return _resp(502, {"error": "The model call failed. Try again."})
    return _resp(200, {"answer": text, "sources": [{f: h[f] for f in SOURCE_FIELDS} for h in hits]})


def _event(path: str, password: str, body: dict | None = None) -> dict:
    """A minimal Lambda function URL (payload v2) event, as CloudFront would forward it."""
    return {"rawPath": path, "requestContext": {"http": {"method": "POST", "path": path}},
            "headers": {"content-type": "application/json", "x-site-password": password},
            "body": json.dumps(body or {}), "isBase64Encoded": False}


def main():
    ap = argparse.ArgumentParser(description="Call the Lambda handler locally with the real site password.")
    ap.add_argument("question")
    ap.add_argument("--mode", default="rerank", choices=MODES)
    args = ap.parse_args()

    pw = site_password()
    print("auth (right password):", handler(_event("/api/auth", pw))["statusCode"])
    res = handler(_event("/api/ask", pw, {"question": args.question, "mode": args.mode}))
    data = json.loads(res["body"])
    print("ask:", res["statusCode"])
    print(json.dumps(data, indent=2)[:3000])


if __name__ == "__main__":
    main()
