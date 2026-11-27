"""Minimal Gemini client with the same `.messages.create(...)` surface the judge tools use for Anthropic.

Talks to the Gemini REST API through httpx (no extra SDK). The judge code builds Anthropic-style content blocks
({"type": "text"} / {"type": "image", "source": {...base64...}}); this adapter converts them to Gemini `parts`.
"""
from __future__ import annotations

import re
import time
from types import SimpleNamespace

import httpx

from config import settings

API_ROOT = "https://generativelanguage.googleapis.com/v1beta/models"
RETRY_STATUS = {429, 500, 502, 503, 504}


def _to_parts(content: list[dict]) -> list[dict]:
    parts: list[dict] = []
    for block in content:
        if block.get("type") == "text":
            parts.append({"text": block["text"]})
        elif block.get("type") == "image":
            src = block["source"]
            parts.append({"inlineData": {"mimeType": src["media_type"], "data": src["data"]}})
        else:
            raise ValueError(f"unsupported content block type: {block.get('type')!r}")
    return parts


class _Messages:
    def __init__(self, owner: "GeminiClient"):
        self._owner = owner

    def create(self, *, model: str, max_tokens: int, system: str, messages: list[dict], temperature: float = 0.0, **_):
        body = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": _to_parts(m["content"])} for m in messages],
            "generationConfig": {"temperature": temperature, "maxOutputTokens": max(max_tokens, 1024),
                                 "responseMimeType": "application/json"},
        }
        data = self._owner.post(model, body)
        candidates = data.get("candidates") or []
        if not candidates:
            raise RuntimeError(f"Gemini returned no candidates (promptFeedback={data.get('promptFeedback')})")
        parts = (candidates[0].get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts)
        return SimpleNamespace(content=[SimpleNamespace(type="text", text=text)])


class GeminiQuotaExceeded(RuntimeError):
    """The daily / long-window quota is used up: retrying immediately is pointless."""


def _retry_after_seconds(resp: httpx.Response) -> float:
    """Seconds the API asks us to wait (0 if not stated)."""
    try:
        for detail in resp.json().get("error", {}).get("details", []):
            m = re.fullmatch(r"([\d.]+)s", str(detail.get("retryDelay", "")))
            if m:
                return float(m.group(1))
    except (ValueError, AttributeError):
        pass
    return 0.0


class GeminiUnavailable(RuntimeError):
    """Gemini did not answer within the time budget (overloaded / timing out)."""


UNAVAILABLE_COOL_OFF_S = 120.0      # after an overload or timeout, skip the judge for 2 minutes


class GeminiClient:
    _blocked_until = 0.0            # shared by all instances: after a quota / overload failure, skip calls until this monotonic time

    def __init__(self, api_key: str, max_retries: int = 5, timeout: float = 60.0, transport: httpx.BaseTransport | None = None,
                 deadline: float | None = None):
        self._key = api_key
        self._retries = max_retries
        self._timeout = timeout
        # Total time budget for one call, retries included. Live demo 26 Nov: a 503 "high demand" plus retries held a
        # text request for 83-111 s before the judge gave up; the local text tools had answered in under 10 s.
        self._deadline = settings.llm_deadline_s if deadline is None else deadline
        self._http = httpx.Client(timeout=timeout, transport=transport)
        self.messages = _Messages(self)

    def _give_up(self, why: str):
        GeminiClient._blocked_until = time.monotonic() + UNAVAILABLE_COOL_OFF_S
        raise GeminiUnavailable(f"Gemini judge unavailable ({why}); skipped for {UNAVAILABLE_COOL_OFF_S / 60:.0f} min.")

    def post(self, model: str, body: dict) -> dict:
        url = f"{API_ROOT}/{model or settings.gemini_model_id}:generateContent"
        wait = GeminiClient._blocked_until - time.monotonic()
        if wait > 0:
            raise GeminiQuotaExceeded(f"Gemini judge paused after a failure; not calling the API for another {wait / 60:.1f} min.")
        start, delay, last = time.monotonic(), 1.0, "no answer"
        for attempt in range(self._retries + 1):
            left = self._deadline - (time.monotonic() - start)
            if left <= 1.0:
                self._give_up(f"no answer within {self._deadline:.0f} s; last: {last}")
            try:
                resp = self._http.post(url, json=body, headers={"x-goog-api-key": self._key}, timeout=min(self._timeout, left))
            except httpx.TimeoutException:
                last = "timeout"
                continue
            if resp.status_code == 429:
                retry_after = _retry_after_seconds(resp)
                if retry_after > 60 or "PerDay" in resp.text:
                    # short cool-off so the next live request does not pay for another doomed call; re-test after 10 minutes at most
                    GeminiClient._blocked_until = time.monotonic() + min(retry_after or 600.0, 600.0)
                    raise GeminiQuotaExceeded(f"Gemini daily quota exhausted (retry in {retry_after / 3600:.1f} h).")
            if resp.status_code in RETRY_STATUS and attempt < self._retries:
                last = f"HTTP {resp.status_code}"
                time.sleep(min(delay, max(0.0, self._deadline - (time.monotonic() - start) - 1.0)))
                delay = min(delay * 2, 20.0)
                continue
            if resp.status_code in RETRY_STATUS:
                self._give_up(f"HTTP {resp.status_code} after {attempt + 1} tries")
            if resp.status_code >= 400:
                raise RuntimeError(f"Gemini API error {resp.status_code}: {resp.text[:200]}")
            return resp.json()
        self._give_up(f"retries exhausted; last: {last}")
