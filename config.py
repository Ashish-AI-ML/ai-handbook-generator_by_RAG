"""Centralized configuration loaded from environment variables."""

import os
import sys
from dotenv import load_dotenv

load_dotenv(override=False)


# ── OpenAI ────────────────────────────────────────────────────
OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
LLM_BASE_URL: str = os.getenv("LLM_BASE_URL", "https://api.openai.com/v1")
LLM_MODEL: str = os.getenv("LLM_MODEL", "gpt-4o-mini")

# ── Embeddings ────────────────────────────────────────────────
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "text-embedding-3-small")
EMBEDDING_DIM: int = int(os.getenv("EMBEDDING_DIM", "1536"))
EMBEDDING_MAX_TOKENS: int = int(os.getenv("EMBEDDING_MAX_TOKENS", "8191"))

# ── Supabase ──────────────────────────────────────────────────
SUPABASE_URL: str = os.getenv("SUPABASE_URL", "")
SUPABASE_KEY: str = os.getenv("SUPABASE_KEY", "")

# ── Handbook defaults ─────────────────────────────────────────
HANDBOOK_TARGET_WORDS: int = int(os.getenv("HANDBOOK_TARGET_WORDS", "20000"))
HANDBOOK_SECTIONS: int = int(os.getenv("HANDBOOK_SECTIONS", "25"))
WORDS_PER_SECTION: int = HANDBOOK_TARGET_WORDS // HANDBOOK_SECTIONS

# ── LightRAG ─────────────────────────────────────────────────
LIGHTRAG_DATA_DIR: str = os.getenv("LIGHTRAG_DATA_DIR", "./lightrag_data")

# ── App ───────────────────────────────────────────────────────
APP_HOST: str = os.getenv("APP_HOST", "0.0.0.0")
APP_PORT: int = int(os.getenv("APP_PORT", "7860"))


def validate() -> list[str]:
    """Return a list of missing-but-required config keys."""
    issues: list[str] = []
    if not OPENAI_API_KEY:
        issues.append("OPENAI_API_KEY is not set")
    if not SUPABASE_URL:
        issues.append("SUPABASE_URL is not set (Supabase features will be disabled)")
    if not SUPABASE_KEY:
        issues.append("SUPABASE_KEY is not set (Supabase features will be disabled)")
    return issues


def print_config_status():
    """Print a friendly summary of configuration on startup."""
    issues = validate()
    print("=" * 55)
    print("  AI Handbook Generator -- Configuration")
    print("=" * 55)
    print(f"  LLM Model       : {LLM_MODEL}")
    print(f"  LLM Base URL    : {LLM_BASE_URL}")
    print(f"  Embedding Model : {EMBEDDING_MODEL}")
    print(f"  Embedding Dim   : {EMBEDDING_DIM}")
    print(f"  Supabase        : {'YES configured' if SUPABASE_URL else 'NO not set'}")
    print(f"  Target Words    : {HANDBOOK_TARGET_WORDS:,}")
    print(f"  Sections        : {HANDBOOK_SECTIONS}")
    print("=" * 55)
    if issues:
        for issue in issues:
            print(f"  WARNING: {issue}")
        print("=" * 55)
