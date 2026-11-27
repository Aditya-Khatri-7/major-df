"""Gemini adapter and provider switch. No network: httpx.MockTransport."""
import json

import httpx
import pytest

from agents.gemini_client import GeminiClient
from agents.llm_utils import parse_judge_output
from config import settings

MSG = [{"role": "user", "content": [{"type": "text", "text": "a"}]}]


def test_converts_blocks_and_returns_text():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        seen["key"] = request.headers["x-goog-api-key"]
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": '{"score": 0.8, "confidence": 0.6, "reason": "x"}'}]}}]})

    client = GeminiClient("k", transport=httpx.MockTransport(handler))
    content = [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "QUJD"}}, {"type": "text", "text": "hi"}]
    resp = client.messages.create(model="gemini-x", max_tokens=100, system="sys", messages=[{"role": "user", "content": content}])
    assert seen["key"] == "k"
    assert seen["body"]["contents"][0]["parts"][0] == {"inlineData": {"mimeType": "image/png", "data": "QUJD"}}
    assert seen["body"]["systemInstruction"]["parts"][0]["text"] == "sys"
    assert parse_judge_output(resp.content[0].text).score == 0.8


def test_http_error_and_no_candidates_raise():
    bad = GeminiClient("k", max_retries=0, transport=httpx.MockTransport(lambda r: httpx.Response(400, text="bad key")))
    with pytest.raises(RuntimeError, match="400"):
        bad.messages.create(model="m", max_tokens=10, system="s", messages=MSG)
    blocked = GeminiClient("k", transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}})))
    with pytest.raises(RuntimeError, match="no candidates"):
        blocked.messages.create(model="m", max_tokens=10, system="s", messages=MSG)


def test_retries_transient_status(monkeypatch):
    monkeypatch.setattr("agents.gemini_client.time.sleep", lambda s: None)
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] < 3:
            return httpx.Response(503, text="busy")
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "{}"}]}}]})

    GeminiClient("k", transport=httpx.MockTransport(handler)).messages.create(model="m", max_tokens=10, system="s", messages=MSG)
    assert calls["n"] == 3


def test_overloaded_judge_gives_up_within_deadline_and_pauses(monkeypatch):
    """Live demo 26 Nov: 503 'high demand' + retries held a text request for 83-111 s. Now: hard budget, then a pause."""
    from agents.gemini_client import GeminiQuotaExceeded, GeminiUnavailable
    monkeypatch.setattr(GeminiClient, "_blocked_until", 0.0)
    clock = {"t": 0.0}
    monkeypatch.setattr("agents.gemini_client.time.monotonic", lambda: clock["t"])
    monkeypatch.setattr("agents.gemini_client.time.sleep", lambda s: clock.__setitem__("t", clock["t"] + s))
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        clock["t"] += 4.0                                          # each attempt takes 4 s
        return httpx.Response(503, text="high demand")

    client = GeminiClient("k", max_retries=50, transport=httpx.MockTransport(handler), deadline=20.0)
    with pytest.raises(GeminiUnavailable):
        client.messages.create(model="m", max_tokens=10, system="s", messages=MSG)
    assert clock["t"] <= 21.0 and calls["n"] < 50                 # stopped by the 20 s budget, not by the retry count
    n = calls["n"]
    with pytest.raises(GeminiQuotaExceeded):                       # next request within 2 min: no network call at all
        client.messages.create(model="m", max_tokens=10, system="s", messages=MSG)
    assert calls["n"] == n
    monkeypatch.setattr(GeminiClient, "_blocked_until", 0.0)


def test_timeout_is_retried(monkeypatch):
    monkeypatch.setattr(GeminiClient, "_blocked_until", 0.0)
    monkeypatch.setattr("agents.gemini_client.time.sleep", lambda s: None)
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] == 1:
            raise httpx.ReadTimeout("slow", request=request)
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": "{}"}]}}]})

    GeminiClient("k", transport=httpx.MockTransport(handler)).messages.create(model="m", max_tokens=10, system="s", messages=MSG)
    assert calls["n"] == 2


def test_provider_switch_selects_key_and_model(monkeypatch):
    monkeypatch.setattr(settings, "llm_provider", "gemini")
    monkeypatch.setattr(settings, "gemini_api_key", "g")
    monkeypatch.setattr(settings, "anthropic_api_key", "")
    assert settings.llm_configured and settings.judge_model_id == settings.gemini_model_id
    monkeypatch.setattr(settings, "llm_provider", "anthropic")
    assert not settings.llm_configured


def test_daily_quota_fails_fast_and_blocks_further_calls(monkeypatch):
    from agents.gemini_client import GeminiClient, GeminiQuotaExceeded
    monkeypatch.setattr(GeminiClient, "_blocked_until", 0.0)
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        return httpx.Response(429, json={"error": {"details": [{"retryDelay": "37545s"}]}}, text="PerDay")

    client = GeminiClient("k", max_retries=5, transport=httpx.MockTransport(handler))
    with pytest.raises(GeminiQuotaExceeded):
        client.messages.create(model="m", max_tokens=10, system="s", messages=MSG)
    with pytest.raises(GeminiQuotaExceeded):                       # second call never reaches the network
        client.messages.create(model="m", max_tokens=10, system="s", messages=MSG)
    assert calls["n"] == 1
    monkeypatch.setattr(GeminiClient, "_blocked_until", 0.0)
