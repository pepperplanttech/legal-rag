"""Download court opinions from CourtListener (REST API v4) into data/docs.jsonl.

Usage:
  export COURTLISTENER_TOKEN=...
  python fetch_data.py --query "medical malpractice expert testimony" --n 30
"""
import argparse
import config
from core import strip_html
import hashlib
import json
import os
import time
import requests

BASE_URL = "https://www.courtlistener.com"
RESOURCE = "/api/rest/v4"


_last_request = 0.0


def retry_after_seconds(value, default: float) -> float:
    """Seconds from a Retry-After header. Only the delta-seconds form is parsed;
    a missing, malformed or HTTP-date value falls back to `default`."""
    try:
        return max(0.0, float(value))
    except (TypeError, ValueError):
        return default


def get(url, params=None, retries=4):
    """GET with pacing: requests are spaced COURTLISTENER_MIN_INTERVAL seconds apart to stay under
    CourtListener's per-minute limit, and a 429 waits as long as its Retry-After header says."""
    global _last_request
    headers = {"Authorization": f"Token {config.COURTLISTENER_TOKEN}"} if config.COURTLISTENER_TOKEN else {}
    for attempt in range(retries):
        time.sleep(max(0.0, _last_request + config.COURTLISTENER_MIN_INTERVAL - time.monotonic()))
        _last_request = time.monotonic()
        r = requests.get(url, params=params, headers=headers, timeout=30)
        if r.status_code == 429:
            wait = retry_after_seconds(r.headers.get("Retry-After"), default=15 * (attempt + 1)) + 1
            print(f"  rate limited, sleeping {wait:.0f}s")
            time.sleep(wait)
            continue
        r.raise_for_status()
        return r.json()
    raise RuntimeError(f"gave up on {url}")


def opinion_text(op: dict) -> str:
    if op.get("plain_text"):
        return op["plain_text"]
    for field in ("html_with_citations", "html", "html_lawbox", "html_columbia", "xml_harvard"):
        if op.get(field):
            return strip_html(op[field])
    return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--query", default='"medical malpractice" AND (deposition OR "expert testimony")')
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--court", default="", help="e.g. 'pa' or 'ca3' (Third Circuit); blank = all")
    args = ap.parse_args()

    if not config.COURTLISTENER_TOKEN:
        print("WARNING: no COURTLISTENER_TOKEN set; full-text opinion fetches will likely fail.")
    minutes = (args.n + 1) * config.COURTLISTENER_MIN_INTERVAL / 60
    print(f"Requests are paced {config.COURTLISTENER_MIN_INTERVAL:g}s apart: at least ~{minutes:.0f} min for {args.n} docs.")

    os.makedirs(config.DATA_DIR, exist_ok=True)
    out_path = os.path.join(config.DATA_DIR, "docs.jsonl")
    params = {"q": args.query, "type": "o", "order_by": "score desc"}
    if args.court:
        params["court"] = args.court

    saved, url = 0, f"{BASE_URL}{RESOURCE}/search/"
    with open(out_path, "w") as out:
        while url and saved < args.n:
            page = get(url, params)
            params = None  # 'next' URL already carries the query
            for hit in page.get("results", []):
                if saved >= args.n:
                    break
                ops = hit.get("opinions") or []
                if not ops:
                    continue
                op_id = ops[0]["id"]
                try:
                    op = get(f"{BASE_URL}{RESOURCE}/opinions/{op_id}/")
                except Exception as e:
                    print(f"  skip opinion {op_id}: {e}")
                    continue
                text = opinion_text(op)
                if len(text) < 1500:
                    continue
                doc = {
                    "doc_id": f"cl-{op_id}",
                    "title": hit.get("caseName", ""),
                    "court": hit.get("court", ""),
                    "date": hit.get("dateFiled", ""),
                    "url": f"{BASE_URL}{hit.get('absolute_url', '')}",
                    "source": "courtlistener",
                    # chain-of-custody basics: hash of the exact text we ingested
                    "sha256": hashlib.sha256(text.encode()).hexdigest(),
                    "text": text,
                }
                out.write(json.dumps(doc) + "\n")
                saved += 1
                print(f"[{saved}/{args.n}] {doc['title'][:70]} ({doc['date']})")
            url = page.get("next")
    print(f"Saved {saved} documents to {out_path}")


if __name__ == "__main__":
    main()
