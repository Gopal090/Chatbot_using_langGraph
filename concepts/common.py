"""Shared helpers for the concept scripts."""
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from langchain_groq import ChatGroq

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

# Windows terminals default to a legacy code page; LLM output often has unicode.
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def get_llm(temperature: float = 0.3) -> ChatGroq:
    """Return a Groq chat model configured from the .env file."""
    return ChatGroq(
        model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        temperature=temperature,
    )
