"""Project paths, configuration, API key loading, and processed file tracking."""

from __future__ import annotations

import copy
import json
import os
import threading
from datetime import datetime
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from src.templates import TEMPLATES

APP_DIR = Path(__file__).resolve().parent.parent
ROOT_DIR = APP_DIR.parent
INPUT_DIR = ROOT_DIR / "input_audio"
OUTPUT_DIR = ROOT_DIR / "output_notes"
ENV_PATH = ROOT_DIR / ".env"
CONFIG_PATH = APP_DIR / "config.json"
TEMP_DIR = APP_DIR / "temp_chunks"
LOG_DIR = APP_DIR / "logs"
STATE_PATH = OUTPUT_DIR / ".processed_state.json"
CHAT_HISTORY_PATH = OUTPUT_DIR / ".chat_history.json"
CHAT_UPLOADS_DIR = OUTPUT_DIR / ".chat_uploads"

SUPPORTED_EXTENSIONS = {
    ".mp3",
    ".wav",
    ".m4a",
    ".ogg",
    ".flac",
    ".aac",
    ".wma",
    ".webm",
    ".mp4",
    ".mkv",
    ".opus",
    ".mpeg",
    ".mpga",
}

LLM_MODELS = [
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
]

TRANSCRIBE_MODELS = [
    "gemini-3.5-transcribe",
    "gemini-transcribe-1",
]

DEFAULT_CONFIG: dict[str, Any] = {
    "mode": "transcribe_then_refine",
    "template": "meeting_notes",
    "llm_model": "gemini-4-hydrogen",
    "transcribe_model": "gemini-3.5-transcribe",
    "language_code": "fa-IR",
    "enable_diarization": True,
    "auto_fallback": True,
    "unified_chunk_minutes": 12,
    "chunk_minutes": 13,
    "overlap_seconds": 15,
    "max_concurrent_jobs": 1,
    "chunk_delay_seconds": 3,
    "custom_vocabulary": [],
    "speaker_hints": "",
    "meeting_context": "",
    "auto_watch_on_web_start": True,
    "port": 8765,
}

_IO_LOCK = threading.Lock()


def ensure_directories() -> None:
    """Ensure required runtime directories exist."""
    for folder in (INPUT_DIR, OUTPUT_DIR, TEMP_DIR, LOG_DIR):
        folder.mkdir(parents=True, exist_ok=True)


def get_api_key() -> str:
    """Load GEMINI_API_KEY freshly from .env or environment."""
    if ENV_PATH.exists():
        load_dotenv(ENV_PATH, override=True)
    else:
        load_dotenv(override=True)
    key = (os.getenv("GEMINI_API_KEY") or "").strip()
    if not key:
        raise RuntimeError(
            "کلید GEMINI_API_KEY در فایل .env تنظیم نشده است. "
            "لطفاً کلید خود را از Google AI Studio در فایل .env قرار دهید."
        )
    return key


def has_api_key() -> bool:
    """Return True if a non-empty GEMINI_API_KEY is configured."""
    try:
        return bool(get_api_key())
    except RuntimeError:
        return False


def normalize_vocabulary(raw: Any) -> list[str]:
    """Normalize custom vocabulary from list or comma/newline-separated string."""
    if raw is None:
        return []
    if isinstance(raw, str):
        items = raw.replace("،", ",").replace("\n", ",").split(",")
    elif isinstance(raw, (list, tuple)):
        items = [str(item) for item in raw]
    else:
        return []
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in items:
        term = item.strip()
        if term and term.lower() not in seen:
            seen.add(term.lower())
            cleaned.append(term)
    return cleaned[:1000]


def _clamp_int(value: Any, default: int, low: int, high: int) -> int:
    try:
        num = int(value)
    except (TypeError, ValueError):
        num = default
    return max(low, min(high, num))


def _sanitize_config(config: dict[str, Any]) -> dict[str, Any]:
    config["custom_vocabulary"] = normalize_vocabulary(config.get("custom_vocabulary"))
    if config.get("mode") not in {"unified", "transcribe_then_refine"}:
        config["mode"] = DEFAULT_CONFIG["mode"]
    if config.get("template") not in TEMPLATES:
        config["template"] = DEFAULT_CONFIG["template"]
    llm = str(config.get("llm_model") or "")
    if not llm or "lite" in llm.lower():
        config["llm_model"] = DEFAULT_CONFIG["llm_model"]
    config["unified_chunk_minutes"] = _clamp_int(config.get("unified_chunk_minutes"), 12, 3, 45)
    config["chunk_minutes"] = _clamp_int(config.get("chunk_minutes"), 13, 3, 14)
    config["overlap_seconds"] = _clamp_int(config.get("overlap_seconds"), 15, 0, 45)
    config["max_concurrent_jobs"] = _clamp_int(config.get("max_concurrent_jobs"), 1, 1, 3)
    config["chunk_delay_seconds"] = _clamp_int(config.get("chunk_delay_seconds"), 3, 0, 30)
    config["port"] = _clamp_int(config.get("port"), 8765, 1024, 65535)
    return config


def load_config() -> dict[str, Any]:
    """Load app/config.json merged over DEFAULT_CONFIG."""
    ensure_directories()
    config = copy.deepcopy(DEFAULT_CONFIG)
    if CONFIG_PATH.exists():
        with _IO_LOCK:
            try:
                loaded = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    config.update(loaded)
            except (json.JSONDecodeError, OSError):
                pass
    return _sanitize_config(config)


def save_config(updates: dict[str, Any]) -> dict[str, Any]:
    """Merge updates into current config and persist to app/config.json."""
    current = load_config()
    for key in DEFAULT_CONFIG:
        if key in updates and updates[key] is not None:
            current[key] = updates[key]
    current = _sanitize_config(current)

    with _IO_LOCK:
        CONFIG_PATH.write_text(
            json.dumps(current, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
    return current


def _file_fingerprint(file_path: Path) -> str:
    """Create a stable fingerprint from filename, byte size, and mtime."""
    stat = file_path.stat()
    return f"{file_path.name}|{stat.st_size}|{int(stat.st_mtime)}"


def load_processed_state() -> dict[str, Any]:
    """Load processed file tracking dictionary."""
    ensure_directories()
    if not STATE_PATH.exists():
        return {}
    with _IO_LOCK:
        try:
            data = json.loads(STATE_PATH.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (json.JSONDecodeError, OSError):
            return {}


def is_file_processed(file_path: Path) -> bool:
    """Check whether file_path with identical size/mtime has already been processed."""
    if not file_path.exists():
        return False
    state = load_processed_state()
    return _file_fingerprint(file_path) in state


def mark_processed(file_path: Path, output_file: Path, mode: str, model: str) -> None:
    """Record a processed input file in output_notes/.processed_state.json."""
    ensure_directories()
    fp = _file_fingerprint(file_path)
    with _IO_LOCK:
        state: dict[str, Any] = {}
        if STATE_PATH.exists():
            try:
                loaded = json.loads(STATE_PATH.read_text(encoding="utf-8"))
                if isinstance(loaded, dict):
                    state = loaded
            except (json.JSONDecodeError, OSError):
                state = {}
        state[fp] = {
            "input_file": file_path.name,
            "output_file": output_file.name,
            "mode": mode,
            "model": model,
            "processed_at": datetime.now().isoformat(timespec="seconds"),
        }
        STATE_PATH.write_text(
            json.dumps(state, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
