"""Dynamic discovery and 24-hour caching of accessible non-lite Gemini models."""

from __future__ import annotations

import json
import re
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from google import genai

from src.logging_setup import get_logger
from src.settings import APP_DIR, get_api_key

CACHE_PATH = APP_DIR / "models_cache.json"
CACHE_TTL_SECONDS = 86400  # 24 hours

DEFAULT_LLM_MODELS = [
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.7-flash",
    "gemini-3.6-flash",
    "gemini-3.5-flash",
]

DEFAULT_TRANSCRIBE_MODELS = [
    "gemini-3.5-transcribe",
    "gemini-transcribe-1",
]

DEFAULT_LIVE_TRANSCRIBE_MODELS = [
    "gemini-3.5-transcribe-live",
    "gemini-transcribe-live-1",
]

_EXCLUDED_LLM_TOKENS = (
    "lite",
    "image",
    "tts",
    "nano-banana",
    "omni",
    "robotics",
    "computer-use",
    "embedding",
    "live",
    "transcribe",
    "deep-research",
    "antigravity",
    "decision",
    "gemma",
    "aqa",
    "lyria",
    "genie",
    "customtools",
    "latest",
    "preview",
    "2.5",
    "2.0",
    "1.5",
    "carbon",
    "neon",
    "argon",
    "pro",
)

_FUTURE_STD_RE = re.compile(r"^gemini-[4-9](?:\.\d+)?-[a-z0-9-]+$")
_VER_RE = re.compile(r"gemini-(\d+)(?:\.(\d+))?")
_CACHE_LOCK = threading.Lock()


def _parse_version_key(name: str) -> tuple[int, int, int, str]:
    """Sort key: newer major/minor versions first, hydrogen > flash > others."""
    m = _VER_RE.search(name)
    major = int(m.group(1)) if m else 0
    minor = int(m.group(2)) if (m and m.group(2)) else 0
    if "hydrogen" in name:
        tier = 3
    elif "flash" in name or "transcribe" in name:
        tier = 2
    else:
        tier = 1
    if name == "gemini-transcribe-1":
        major, minor, tier = 1, 0, 1
    return (major, minor, tier, name)


def _is_eligible_llm_model(name: str) -> bool:
    if not name.startswith("gemini-"):
        return False
    if any(tok in name for tok in _EXCLUDED_LLM_TOKENS):
        return False
    if "hydrogen" in name or "flash" in name:
        return True
    return bool(_FUTURE_STD_RE.match(name))


def _is_eligible_transcribe_model(name: str) -> bool:
    return name.startswith("gemini-") and "transcribe" in name and "live" not in name


def _is_eligible_live_transcribe_model(name: str) -> bool:
    return name.startswith("gemini-") and "transcribe" in name and "live" in name


def _filter_non_lite(models: list[str]) -> list[str]:
    return [m for m in models if "lite" not in m.lower()]


def discover_models_from_api(api_key: str) -> dict[str, Any]:
    """Query Gemini v1beta catalog and extract sorted non-lite LLM & Transcribe models."""
    logger = get_logger()
    client = genai.Client(
        api_key=api_key,
        http_options={"api_version": "v1beta", "timeout": 15_000, "retry_options": {"attempts": 1}},
    )
    raw_models = list(client.models.list())
    llm_set: set[str] = set()
    transcribe_set: set[str] = set()
    live_transcribe_set: set[str] = set()

    for m in raw_models:
        name = (getattr(m, "name", "") or "").replace("models/", "").strip()
        if not name:
            continue
        if _is_eligible_live_transcribe_model(name):
            live_transcribe_set.add(name)
        elif _is_eligible_transcribe_model(name):
            transcribe_set.add(name)
        elif _is_eligible_llm_model(name):
            llm_set.add(name)

    llm_models = sorted(llm_set, key=_parse_version_key, reverse=True) or list(DEFAULT_LLM_MODELS)
    transcribe_models = sorted(transcribe_set, key=_parse_version_key, reverse=True) or list(DEFAULT_TRANSCRIBE_MODELS)
    live_transcribe_models = (
        sorted(live_transcribe_set, key=_parse_version_key, reverse=True)
        or list(DEFAULT_LIVE_TRANSCRIBE_MODELS)
    )

    payload = {
        "updated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "timestamp": time.time(),
        "llm_models": llm_models,
        "transcribe_models": transcribe_models,
        "live_transcribe_models": live_transcribe_models,
    }
    with _CACHE_LOCK:
        CACHE_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    logger.info(
        "لیست مدل‌ها از API به‌روزرسانی شد | LLM (%d): %s | Transcribe (%d): %s | Live (%d): %s",
        len(llm_models),
        ", ".join(llm_models),
        len(transcribe_models),
        ", ".join(transcribe_models),
        len(live_transcribe_models),
        ", ".join(live_transcribe_models),
    )
    return payload


def _read_cache() -> dict[str, Any] | None:
    if not CACHE_PATH.exists():
        return None
    with _CACHE_LOCK:
        try:
            data = json.loads(CACHE_PATH.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
    if not isinstance(data, dict):
        return None
    llm = _filter_non_lite([str(x) for x in data.get("llm_models", [])])
    trn = [str(x) for x in data.get("transcribe_models", [])]
    live_trn = [str(x) for x in data.get("live_transcribe_models", [])]
    if not llm or not trn or not live_trn:
        return None
    data["llm_models"] = llm
    data["transcribe_models"] = trn
    data["live_transcribe_models"] = live_trn
    return data


def get_available_models(force_refresh: bool = False) -> dict[str, Any]:
    """Return current non-lite LLM & Transcribe model lists using 24h cache with safe fallback."""
    cached = _read_cache()
    if not force_refresh and cached is not None:
        age = time.time() - float(cached.get("timestamp", 0))
        if 0 <= age < CACHE_TTL_SECONDS:
            return cached

    try:
        api_key = get_api_key()
        return discover_models_from_api(api_key)
    except Exception as exc:
        get_logger().warning("امکان استعلام آنلاین لیست مدل‌ها نبود (%s)؛ استفاده از لیست کش/پیش‌فرض.", str(exc)[:140])
        if cached is not None:
            return cached
        return {
            "updated_at": "پیش‌فرض آفلاین",
            "timestamp": 0,
            "llm_models": list(DEFAULT_LLM_MODELS),
            "transcribe_models": list(DEFAULT_TRANSCRIBE_MODELS),
            "live_transcribe_models": list(DEFAULT_LIVE_TRANSCRIBE_MODELS),
        }
