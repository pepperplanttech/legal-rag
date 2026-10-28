"""OPTIONAL: OCR your own scanned PDFs with Amazon Textract and append them to data/docs.jsonl.
Keeps page numbers so answers can cite 'p. 4' -- the provenance point for the interview.

Multi-page PDFs require the async API, which reads from S3:
  export TEXTRACT_BUCKET=my-bucket
  python ocr_textract.py scans/*.pdf
"""
import hashlib
import json
import os
import sys
import time

import boto3

import config


def ocr_pdf(path: str) -> list[str]:
    s3 = boto3.client("s3", region_name=config.AWS_REGION)
    tx = boto3.client("textract", region_name=config.AWS_REGION)
    key = f"textract-input/{os.path.basename(path)}"
    s3.upload_file(path, config.TEXTRACT_BUCKET, key)

    job = tx.start_document_text_detection(
        DocumentLocation={"S3Object": {"Bucket": config.TEXTRACT_BUCKET, "Name": key}}
    )["JobId"]
    while True:
        resp = tx.get_document_text_detection(JobId=job)
        if resp["JobStatus"] in ("SUCCEEDED", "FAILED"):
            break
        time.sleep(3)
    if resp["JobStatus"] == "FAILED":
        raise RuntimeError(f"Textract failed on {path}")

    blocks, token = list(resp["Blocks"]), resp.get("NextToken")
    while token:
        resp = tx.get_document_text_detection(JobId=job, NextToken=token)
        blocks += resp["Blocks"]
        token = resp.get("NextToken")

    pages: dict[int, list[str]] = {}
    for b in blocks:
        if b["BlockType"] == "LINE":
            pages.setdefault(b.get("Page", 1), []).append(b["Text"])
    return ["\n".join(pages[p]) for p in sorted(pages)]


def main(paths):
    if not config.TEXTRACT_BUCKET:
        sys.exit("Set TEXTRACT_BUCKET to an S3 bucket you own.")
    os.makedirs(config.DATA_DIR, exist_ok=True)
    with open(os.path.join(config.DATA_DIR, "docs.jsonl"), "a") as out:
        for path in paths:
            pages = ocr_pdf(path)
            # Page markers survive chunking so citations can point at a page.
            text = "\n\n".join(f"[Page {i}]\n{t}" for i, t in enumerate(pages, start=1))
            raw = open(path, "rb").read()
            doc = {
                "doc_id": "scan-" + hashlib.sha256(raw).hexdigest()[:12],
                "title": os.path.basename(path),
                "court": "", "date": "", "url": "",
                "source": "textract",
                "sha256": hashlib.sha256(raw).hexdigest(),  # hash of the ORIGINAL file
                "text": text,
            }
            out.write(json.dumps(doc) + "\n")
            print(f"OCR'd {path}: {len(pages)} pages")


if __name__ == "__main__":
    main(sys.argv[1:])
