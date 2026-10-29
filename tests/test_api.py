import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import api

HIT = {"chunk_id": "42#0", "doc_id": "42", "title": "Doe v. Roe", "court": "3d Cir.", "date": "2020-01-01",
       "url": "https://www.courtlistener.com/opinion/42/", "text": "passage", "indexed_text": "header + passage"}


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """No AWS: fixed password, canned answer, no retriever, no 1s sleep on bad passwords."""
    monkeypatch.setattr(api, "site_password", lambda: "right-pass")
    monkeypatch.setattr(api, "answer", lambda q, r, mode: (f"Answer to {q} via {mode} [S1]", [HIT]))
    monkeypatch.setattr(api, "get_retriever", lambda: None)
    monkeypatch.setattr(api.time, "sleep", lambda s: None)


def call(path, password="right-pass", body=None, method="POST"):
    event = api._event(path, password, body)
    event["requestContext"]["http"]["method"] = method
    res = api.handler(event)
    return res["statusCode"], json.loads(res["body"])


def test_wrong_or_missing_password_is_rejected():
    assert call("/api/auth", password="nope")[0] == 401
    assert call("/api/ask", password="", body={"question": "q"})[0] == 401


def test_auth_ok():
    assert call("/api/auth") == (200, {"ok": True})


def test_ask_keeps_source_provenance():
    status, data = call("/api/ask", body={"question": "causation?", "mode": "hybrid"})
    assert status == 200 and data["answer"] == "Answer to causation? via hybrid [S1]"
    src = data["sources"][0]
    assert {k: src[k] for k in ("chunk_id", "title", "court", "date", "url")} == \
           {k: HIT[k] for k in ("chunk_id", "title", "court", "date", "url")}
    assert "indexed_text" not in src


@pytest.mark.parametrize("body", [{}, {"question": "  "}, {"question": "x" * 1001}, {"question": "q", "mode": "magic"}])
def test_bad_ask_input_is_400(body):
    assert call("/api/ask", body=body)[0] == 400


def test_non_post_and_unknown_path():
    assert call("/api/ask", method="GET")[0] == 405
    assert call("/api/other")[0] == 404
