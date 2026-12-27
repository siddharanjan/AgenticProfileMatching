"""Load model settings only when the recruiter enables AI parsing."""

import os
from pathlib import Path

from dotenv import load_dotenv


def load_openai_config() -> None:
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    if os.getenv("LLM_PROVIDER", "openai").lower() != "openai":
        raise ValueError("This phase supports LLM_PROVIDER=openai only.")
    if not os.getenv("OPENAI_API_KEY", "").strip():
        raise ValueError("Set OPENAI_API_KEY in the environment or local .env file.")


def openai_model() -> str:
    load_openai_config()
    return os.getenv("OPENAI_MODEL", "gpt-4o-mini")
