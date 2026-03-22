# AI CLI Chat (Streaming Demo)

Minimal Python CLI chat with streaming output and latency metrics.

Features: streaming tokens, TTFT + total latency, multi-turn history, env-var config, OpenAI-compatible (works with local model endpoints too).

---

## Project Structure

    ai_cli_chat/
    ├── main.py          # entry point
    ├── client.py        # provider abstraction
    ├── config.py        # env-based config
    ├── requirements.txt
    └── README.md

---

## Quick Start

**1. Create virtual environment**

    cd ai_cli_chat
    python -m venv .venv
    source .venv/bin/activate     # Windows: .venv\Scripts\activate

**2. Install dependencies**

    pip install -r requirements.txt

**3. Set environment variables**

    export OPENAI_API_KEY=sk-...         # required

    # optional
    export OPENAI_MODEL=gpt-4o-mini      # default: gpt-4o-mini
    export OPENAI_BASE_URL=              # blank = OpenAI; set for proxy / local
    export SYSTEM_PROMPT="You are a helpful assistant."
    export MAX_HISTORY=10                # keep last N turns; 0 = unlimited

**4. Run**

    python main.py

---

## Sample Terminal Output

    ============================================================
      AI CLI Chat  |  model: gpt-4o-mini
      Type 'exit' or 'quit' to stop.
    ============================================================

    You: What is the capital of France?

    Assistant: The capital of France is **Paris**. It is the largest
    city in France and serves as the country's political, cultural,
    and economic hub...

      [TTFT: 0.312s | Total: 1.847s | Model: gpt-4o-mini]

    ------------------------------------------------------------

    You: Tell me one fun fact about it.

    Assistant: One fun fact about Paris: the Eiffel Tower was
    originally intended to be a temporary structure, built for
    the 1889 World's Fair, and was almost demolished in 1909...

      [TTFT: 0.289s | Total: 2.103s | Model: gpt-4o-mini]

    ------------------------------------------------------------

    You: exit
    Bye!

---

## Connecting to a Local Model

Point `OPENAI_BASE_URL` at any OpenAI-spec server:

    # Ollama (run: ollama serve)
    export OPENAI_BASE_URL=http://localhost:11434/v1
    export OPENAI_API_KEY=ollama
    export OPENAI_MODEL=llama3

    # vLLM
    export OPENAI_BASE_URL=http://localhost:8000/v1
    export OPENAI_API_KEY=token-abc123
    export OPENAI_MODEL=meta-llama/Meta-Llama-3-8B-Instruct

No code changes needed — `client.py` passes `base_url` straight to the OpenAI SDK.

---

## Next Steps / Upgrade Path

### 1. Toward a real AI Infra / Serving demo

- Add async support (`AsyncOpenAI`) so you can handle multiple users concurrently
- Wrap the REPL in a FastAPI server with a `/chat` SSE endpoint
- Add request-id tracing and structured logging (JSON logs per request)
- Expose a Prometheus `/metrics` endpoint with p50/p95/p99 latency histograms
- Add a token-count column to latency output (tokens/s throughput)

### 2. Batching

**Concept:** instead of one request at a time, collect N prompts and dispatch them in parallel.

**Lightweight sketch (`batch_demo.py`):**

    import asyncio
    from openai import AsyncOpenAI

    async def ask(client, prompt: str) -> str:
        full = []
        async with client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role": "user", "content": prompt}],
            stream=True,
        ) as stream:
            async for chunk in stream:
                full.append(chunk.choices[0].delta.content or "")
        return "".join(full)

    async def batch(prompts: list[str]) -> list[str]:
        client = AsyncOpenAI()
        return await asyncio.gather(*[ask(client, p) for p in prompts])

    if __name__ == "__main__":
        prompts = ["What is 2+2?", "Capital of Japan?", "Who wrote Hamlet?"]
        results = asyncio.run(batch(prompts))
        for p, r in zip(prompts, results):
            print(f"Q: {p}\nA: {r}\n")

This pattern scales naturally: swap `asyncio.gather` for a task queue (Celery, Ray) when you need backpressure, retries, and priority scheduling.

### 3. Multi-provider / provider abstraction

`client.py` already defines the interface. Extending it:

    class AnthropicClient:
        """Drop-in replacement for ChatClient."""
        def stream(self, messages: list[dict]) -> StreamResult:
            # wrap anthropic SDK here
            ...

    class OllamaClient:
        """Points at local Ollama via OpenAI-compat layer."""
        def __init__(self, model="llama3"):
            # reuse ChatClient with base_url override
            self._inner = ChatClient(
                api_key="ollama",
                model=model,
                base_url="http://localhost:11434/v1",
            )
        def stream(self, messages):
            return self._inner.stream(messages)

Then `main.py` just does:

    client = pick_client(cfg["provider"])   # "openai" | "anthropic" | "ollama"
    run_repl(client, cfg)

No changes to `run_repl` — the abstraction layer keeps the REPL provider-agnostic.
