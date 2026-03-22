"""
client.py — thin provider abstraction over OpenAI streaming API.

Design intent:
  - ChatClient is the only class callers touch.
  - To add a new provider (Anthropic, local Ollama, etc.), subclass or swap
    the internal _call_stream method — nothing else changes.
  - Returns a StreamResult generator so the caller controls printing / parsing.
"""

import time
from dataclasses import dataclass, field
from collections.abc import Generator
from typing import Optional
from openai import OpenAI


# ── Data types ────────────────────────────────────────────────────────────────

@dataclass
class LatencyMetrics:
    ttft:  float = 0.0   # time-to-first-token  (seconds)
    total: float = 0.0   # total response time  (seconds)


@dataclass
class StreamResult:
    """Returned by ChatClient.stream(); iterate to get tokens."""
    _gen:    Generator        = field(repr=False)
    metrics: LatencyMetrics   = field(default_factory=LatencyMetrics)

    def __iter__(self):
        return self._gen


# ── Provider: OpenAI ──────────────────────────────────────────────────────────

class ChatClient:
    """
    Wraps OpenAI (or compatible) streaming completions.

    Compatible with any OpenAI-spec endpoint, e.g.:
      - OpenAI API
      - Azure OpenAI  (set base_url + api_key accordingly)
      - Ollama        (base_url="http://localhost:11434/v1", api_key="ollama")
      - vLLM / LM Studio / etc.
    """

    def __init__(self, api_key: str, model: str, base_url: Optional[str] = None):
        self.model = model
        kwargs = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        self._client = OpenAI(**kwargs)

    def stream(self, messages: list[dict]) -> StreamResult:
        """
        Start a streaming completion and return a StreamResult.

        Usage:
            result = client.stream(messages)
            for token in result:
                print(token, end="", flush=True)
            print(result.metrics)
        """
        metrics = LatencyMetrics()

        def _gen() -> Generator:
            t_start       = time.perf_counter()
            t_first_token = None

            with self._client.chat.completions.create(
                model=self.model,
                messages=messages,
                stream=True,
            ) as stream:
                for chunk in stream:
                    token = chunk.choices[0].delta.content or ""
                    if not token:
                        continue
                    if t_first_token is None:
                        t_first_token = time.perf_counter()
                        metrics.ttft = t_first_token - t_start
                    yield token

            metrics.total = time.perf_counter() - t_start

        result = StreamResult(_gen=_gen())
        return result
