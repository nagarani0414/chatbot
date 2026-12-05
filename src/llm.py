"""Optional LLM layer: an OpenAI-compatible chat client (stdlib only),
a disabled-by-default null client, and a stub for tests.

Design rules the engine enforces (see engine.py):
- No API key in the environment -> NullLLMClient -> the LLM path is
  simply off and every reply is the deterministic one, byte-for-byte.
- Guardrails run BEFORE any LLM call; the LLM never sees a message
  that a guardrail answered.
- The LLM may only (a) propose an intent from the known intent list
  when the rule classifier abstains, and (b) rephrase a benefits
  answer whose facts and citation were already computed
  deterministically. It never supplies facts, claim data, or provider
  data — those come only from the tools.
- Any error or timeout falls back to the deterministic reply.

Configuration (environment only, nothing in code):
    CHATBOT_LLM_API_KEY     required to enable the HTTP client
    CHATBOT_LLM_BASE_URL    default https://api.openai.com/v1
    CHATBOT_LLM_MODEL       default gpt-4o-mini
    CHATBOT_LLM_TIMEOUT     seconds, default 5
"""
from __future__ import annotations

import json
import os
import urllib.request


class LLMError(Exception):
    """Any LLM failure; the engine treats it as 'fall back'."""


class NullLLMClient:
    """The default: LLM disabled. Every call raises LLMError so callers
    take their fallback path; `enabled` is False so the engine can
    skip the attempt entirely."""

    enabled = False

    def complete(self, system: str, user: str) -> str:
        raise LLMError("LLM is disabled (no CHATBOT_LLM_API_KEY)")


class HttpLLMClient:
    """OpenAI-compatible /chat/completions over stdlib urllib."""

    enabled = True

    def __init__(self, api_key: str, base_url: str, model: str,
                 timeout: float = 5.0):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.timeout = timeout

    def complete(self, system: str, user: str) -> str:
        body = json.dumps({
            "model": self.model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "temperature": 0,
        }).encode()
        req = urllib.request.Request(
            f"{self.base_url}/chat/completions", data=body, method="POST",
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {self.api_key}"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                data = json.loads(resp.read())
            return data["choices"][0]["message"]["content"]
        except Exception as e:  # network, timeout, bad JSON, bad shape
            raise LLMError(str(e)) from e


class StubLLMClient:
    """Test double: records every call, returns a canned response (or
    raises a canned error). Lets tests prove routing and fallback
    without any network."""

    enabled = True

    def __init__(self, response: str = "", error: Exception | None = None):
        self.response = response
        self.error = error
        self.calls: list = []

    def complete(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        if self.error is not None:
            raise self.error
        return self.response


def client_from_env(env: dict | None = None) -> NullLLMClient | HttpLLMClient:
    """Build the client from the environment. No key -> disabled."""
    env = os.environ if env is None else env
    key = env.get("CHATBOT_LLM_API_KEY")
    if not key:
        return NullLLMClient()
    try:
        timeout = float(env.get("CHATBOT_LLM_TIMEOUT", "5"))
    except ValueError:
        timeout = 5.0
    return HttpLLMClient(
        api_key=key,
        base_url=env.get("CHATBOT_LLM_BASE_URL",
                         "https://api.openai.com/v1"),
        model=env.get("CHATBOT_LLM_MODEL", "gpt-4o-mini"),
        timeout=timeout)
