"""
config.py — all configuration loaded from environment variables.
Loads .env automatically if present (via python-dotenv).
"""

import os
import sys

from dotenv import load_dotenv

load_dotenv()  # reads .env from cwd (or parent dirs); no-op if file absent


def load() -> dict:
    api_key = os.getenv("OPENAI_API_KEY", "")
    if not api_key:
        print("Error: OPENAI_API_KEY is not set.", file=sys.stderr)
        sys.exit(1)

    return {
        "api_key":      api_key,
        "model":        os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
        "base_url":     os.getenv("OPENAI_BASE_URL"),   # None → OpenAI default
        "system":       os.getenv("SYSTEM_PROMPT", "You are a helpful assistant."),
        # Max turns kept in history (0 = unlimited)
        "max_history":  int(os.getenv("MAX_HISTORY", "0")),
    }
