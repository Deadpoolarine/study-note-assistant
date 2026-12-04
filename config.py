"""Settings. Values come from, in order: built-in defaults, then settings.json
(written by `python evaluate.py choose`). API keys come only from the environment
or the .env file."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # the tests can run without it
    load_dotenv = None

ROOT = Path(__file__).resolve().parent
if load_dotenv:
    load_dotenv(ROOT / ".env")

DATA_DIR = Path(os.getenv("DATA_DIR", ROOT / "data"))
CHROMA_DIR = DATA_DIR / "chroma"            # used by the app
EVAL_CHROMA_DIR = DATA_DIR / "eval_chroma"  # separate, so uploads cannot affect tests
SETTINGS_PATH = ROOT / "settings.json"

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# The model reads at most 256 word pieces, and 2 are special tokens.
MAX_CHUNK_TOKENS = 254

NOT_FOUND = "Not found in your notes"
MAX_UPLOAD_MB = 25
MAX_QUESTION_CHARS = 1000

DEFAULT_MODELS = {
    "groq": "openai/gpt-oss-20b",
    "gemini": "gemini-3.5-flash-lite",
    "ollama": "llama3.2:3b",
}


@dataclass(frozen=True)
class Settings:
    chunk_size: int = 192
    overlap: int = 38
    top_k: int = 5
    # Cosine similarity below which the model is not called.
    # 0.25 is only a starting guess. Tune it on your practice questions.
    min_score: float = 0.25

    def validate(self) -> "Settings":
        if not 20 <= self.chunk_size <= MAX_CHUNK_TOKENS:
            raise ValueError(f"chunk_size must be between 20 and {MAX_CHUNK_TOKENS}")
        if not 0 <= self.overlap < self.chunk_size:
            raise ValueError("overlap must be at least 0 and smaller than chunk_size")
        if self.top_k < 1:
            raise ValueError("top_k must be at least 1")
        if not -1 <= self.min_score <= 1:
            raise ValueError("min_score must be between -1 and 1")
        return self


def load_settings(path: Path = SETTINGS_PATH) -> Settings:
    values = asdict(Settings())
    if path.exists():
        values.update(json.loads(path.read_text(encoding="utf-8")))
    return Settings(**values).validate()


def save_settings(settings: Settings, path: Path = SETTINGS_PATH) -> None:
    path.write_text(json.dumps(asdict(settings.validate()), indent=2), encoding="utf-8")


def llm_provider() -> str:
    return os.getenv("LLM_PROVIDER", "groq").strip().lower()


def llm_model() -> str:
    return os.getenv("LLM_MODEL", "").strip() or DEFAULT_MODELS.get(llm_provider(), "")
