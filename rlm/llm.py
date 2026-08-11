"""
Pluggable LLM backends for the RLM agent.

Supports:
  - Gemini (Google AI Studio API key — free tier available)
  - Anthropic (Claude API key)
  - Any OpenAI-compatible endpoint (Ollama, vLLM, LM Studio — free/local, no key needed)

Add a new provider by subclassing LLMProvider and registering it in get_provider().
"""

import os
import re
import time
from typing import Callable, Dict, List, Optional

RATE_LIMIT_MARKERS = ("429", "RESOURCE_EXHAUSTED", "rate_limit", "rate limit", "overloaded")
_RETRY_DELAY_RE = re.compile(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s?")


def _is_rate_limit_error(err: Exception) -> bool:
    text = str(err)
    return any(marker in text for marker in RATE_LIMIT_MARKERS)


def _extract_retry_delay(err: Exception) -> Optional[float]:
    match = _RETRY_DELAY_RE.search(str(err))
    return float(match.group(1)) if match else None


def call_with_retry(fn: Callable[[], str], max_retries: int = 4) -> str:
    """Call fn(); on a rate-limit error, wait (using the API's own suggested
    delay if it gave one, else exponential backoff) and retry, instead of
    letting one 429 crash the whole chat session."""
    for attempt in range(max_retries + 1):
        try:
            return fn()
        except Exception as e:
            if not _is_rate_limit_error(e) or attempt >= max_retries:
                raise
            delay = _extract_retry_delay(e) or (5 * (2 ** attempt))
            print(f"[rlm] rate limited — waiting {delay:.0f}s before retry ({attempt + 1}/{max_retries})...")
            time.sleep(delay + 1)
    raise RuntimeError("unreachable")  # pragma: no cover


class LLMProvider:
    """Base class every backend implements."""

    def complete(self, messages: List[Dict[str, str]], system: str = "") -> str:
        raise NotImplementedError


class GeminiProvider(LLMProvider):
    """Google Gemini via the google-genai SDK. Free-tier API key from aistudio.google.com."""

    def __init__(self, model: str = "gemini-2.5-flash", api_key: Optional[str] = None, max_retries: int = 4):
        from google import genai

        api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("Set GEMINI_API_KEY env var or pass api_key=")
        self.client = genai.Client(api_key=api_key)
        self.model_name = model
        self.max_retries = max_retries

    def complete(self, messages: List[Dict[str, str]], system: str = "") -> str:
        from google.genai import types

        contents = [
            types.Content(role=("user" if m["role"] == "user" else "model"), parts=[types.Part(text=m["content"])])
            for m in messages
        ]
        config = types.GenerateContentConfig(system_instruction=system or None)

        def _call():
            resp = self.client.models.generate_content(model=self.model_name, contents=contents, config=config)
            return resp.text

        return call_with_retry(_call, max_retries=self.max_retries)


class AnthropicProvider(LLMProvider):
    """Claude via the Anthropic API."""

    def __init__(
        self,
        model: str = "claude-sonnet-4-6",
        api_key: Optional[str] = None,
        max_retries: int = 4,
        max_tokens: int = 8192,
    ):
        import anthropic

        api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            raise RuntimeError("Set ANTHROPIC_API_KEY env var or pass api_key=")
        self.client = anthropic.Anthropic(api_key=api_key)
        self.model = model
        self.max_retries = max_retries
        self.max_tokens = max_tokens

    def complete(self, messages: List[Dict[str, str]], system: str = "") -> str:
        def _call():
            resp = self.client.messages.create(
                model=self.model,
                max_tokens=self.max_tokens,
                system=system,
                messages=messages,
            )
            return "".join(block.text for block in resp.content if block.type == "text")

        return call_with_retry(_call, max_retries=self.max_retries)


class OpenAICompatProvider(LLMProvider):
    """Any OpenAI-compatible endpoint — Ollama, vLLM, LM Studio. No API key needed for local use."""

    def __init__(
        self,
        model: str = "llama3.3",
        base_url: str = "http://localhost:11434/v1",
        api_key: str = "not-needed",
        max_retries: int = 4,
    ):
        from openai import OpenAI

        self.client = OpenAI(base_url=base_url, api_key=api_key)
        self.model = model
        self.max_retries = max_retries

    def complete(self, messages: List[Dict[str, str]], system: str = "") -> str:
        full_messages = ([{"role": "system", "content": system}] if system else []) + messages

        def _call():
            resp = self.client.chat.completions.create(model=self.model, messages=full_messages)
            return resp.choices[0].message.content

        return call_with_retry(_call, max_retries=self.max_retries)


def get_provider(name: str = "gemini", **kwargs) -> LLMProvider:
    name = name.lower()
    if name == "gemini":
        return GeminiProvider(**kwargs)
    if name == "anthropic":
        return AnthropicProvider(**kwargs)
    if name in ("openai-compat", "ollama", "local"):
        return OpenAICompatProvider(**kwargs)
    raise ValueError(f"Unknown provider: {name}")
