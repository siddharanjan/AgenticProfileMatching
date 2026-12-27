"""Load model settings only when the recruiter enables AI parsing."""

import os
from pathlib import Path

from dotenv import load_dotenv


def load_cohere_config() -> None:
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
    if os.getenv("LLM_PROVIDER", "cohere").lower() != "cohere":
        raise ValueError("This phase supports LLM_PROVIDER=cohere only.")
    if not os.getenv("COHERE_API_KEY", "").strip():
        raise ValueError("Set COHERE_API_KEY in the environment or local .env file.")


def cohere_model() -> str:
    load_cohere_config()
    return os.getenv("COHERE_MODEL", "command-a-03-2025")
