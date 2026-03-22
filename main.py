#!/usr/bin/env python3
"""
Version B: Structured AI CLI Chat — entry point.

Uses config.py (env vars) + client.py (provider abstraction).

Usage:
    export OPENAI_API_KEY=sk-...
    python main.py
"""

import sys
import readline  # enables arrow keys, cursor movement, and input history
import config
from client import ChatClient


def trim_history(messages: list[dict], max_turns: int) -> list[dict]:
    """
    Keep only the system message + last `max_turns` user/assistant pairs.
    A 'turn' = 1 user msg + 1 assistant msg = 2 messages.
    """
    if max_turns <= 0:
        return messages
    system  = [m for m in messages if m["role"] == "system"]
    convo   = [m for m in messages if m["role"] != "system"]
    trimmed = convo[-(max_turns * 2):]
    return system + trimmed


def run_repl(client: ChatClient, cfg: dict) -> None:
    messages = [{"role": "system", "content": cfg["system"]}]
    model    = cfg["model"]

    print("=" * 60)
    print(f"  AI CLI Chat (v2)  |  model: {model}")
    print("  Type 'exit' or 'quit' to stop.")
    print("=" * 60)

    while True:
        print()
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not user_input:
            continue
        if user_input.lower() in {"exit", "quit"}:
            print("Bye!")
            break

        messages.append({"role": "user", "content": user_input})

        # Optionally trim conversation history
        messages = trim_history(messages, cfg["max_history"])

        print("\nAssistant: ", end="", flush=True)
        full_reply = []

        try:
            result = client.stream(messages)
            for token in result:
                print(token, end="", flush=True)
                full_reply.append(token)
        except Exception as e:
            print(f"\n[Error] {e}", file=sys.stderr)
            messages.pop()   # drop failed user turn
            continue

        m = result.metrics
        print(
            f"\n\n  \033[90m[TTFT: {m.ttft:.3f}s | Total: {m.total:.3f}s"
            f" | Model: {model}]\033[0m"
        )
        messages.append({"role": "assistant", "content": "".join(full_reply)})
        print("\n" + "-" * 60)


def main() -> None:
    cfg    = config.load()
    client = ChatClient(
        api_key  = cfg["api_key"],
        model    = cfg["model"],
        base_url = cfg["base_url"],
    )
    run_repl(client, cfg)


if __name__ == "__main__":
    main()
