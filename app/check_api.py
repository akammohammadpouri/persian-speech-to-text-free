"""Standalone API key & model availability checker (never prints the API key)."""

from __future__ import annotations

import base64
import io
import sys
import wave
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

from google import genai

from src.model_registry import get_available_models
from src.settings import get_api_key

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _make_silent_wav_b64() -> str:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(b"\x00\x00" * 16000)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _classify_probe_error(msg: str) -> str:
    lower = msg.lower()
    if "429" in msg or "resource_exhausted" in lower or "rate limit" in lower:
        return "QUOTA"
    if "timed out" in lower or "timeout" in lower:
        return "TIMEOUT"
    return "FAIL"


def main() -> int:
    try:
        api_key = get_api_key()
    except RuntimeError as exc:
        print(f"[ERROR] {exc}")
        return 1

    print("[OK] GEMINI_API_KEY found in .env (hidden for security).")

    v1_client = genai.Client(
        api_key=api_key,
        http_options={"timeout": 25_000, "retry_options": {"attempts": 1}},
    )
    beta_client = genai.Client(
        api_key=api_key,
        http_options={"api_version": "v1beta", "timeout": 25_000, "retry_options": {"attempts": 1}},
    )

    print("\n--- Fetching accessible model catalog ---")
    models = list(beta_client.models.list())
    transcribe_list: list[str] = []
    live_list: list[str] = []
    flash_list: list[str] = []

    for m in models:
        name = (getattr(m, "name", "") or "").replace("models/", "")
        methods = getattr(m, "supported_actions", None) or getattr(m, "supported_generation_methods", None) or []
        if "transcribe" in name and "live" not in name:
            transcribe_list.append(name)
        elif "live" in name or "bidiGenerateContent" in methods:
            live_list.append(name)
        elif any(k in name for k in ("hydrogen", "neon", "carbon", "flash", "pro")):
            if not any(x in name for x in ("image", "tts", "nano-banana", "omni", "robotics", "computer-use")):
                flash_list.append(name)

    print(f"Total catalog entries: {len(models)}")
    print("Transcribe models:", ", ".join(transcribe_list) or "-")
    print("Multimodal/Reasoning candidates:", ", ".join(flash_list[:12]) or "-")
    print("Live streaming models (Phase 2):", ", ".join(live_list) or "-")

    print("\n--- Probing recommended non-lite free-tier models ---")
    avail = get_available_models(force_refresh=True)
    llm_list = avail["llm_models"]
    trn_list = avail["transcribe_models"]
    wav_b64 = _make_silent_wav_b64()
    llm_ok = 0
    transcribe_ok = 0

    for model_name in llm_list:
        try:
            v1_client.interactions.create(
                model=model_name,
                input=[
                    {"type": "text", "text": "Reply with OK."},
                    {"type": "audio", "data": wav_b64, "mime_type": "audio/wav"},
                ],
                store=False,
            )
            llm_ok += 1
            print(f"  [OK]      {model_name} (v1 Interactions audio+text)")
        except Exception as exc:
            msg = str(exc)
            tag = _classify_probe_error(msg)
            print(f"  [{tag:7s}] {model_name}: {msg[:150]}")

    for model_name in trn_list:
        try:
            beta_client.interactions.create(
                model=model_name,
                input=[{"type": "audio", "data": wav_b64, "mime_type": "audio/wav"}],
                generation_config={
                    "transcription_config": {
                        "mode": {"type": "verbatim", "diarization_mode": "speaker"},
                        "language_codes": ["fa-IR"],
                    }
                },
                store=False,
            )
            transcribe_ok += 1
            print(f"  [OK]      {model_name} (v1beta Transcribe + fa-IR + diarization)")
        except Exception as exc:
            msg = str(exc)
            tag = _classify_probe_error(msg)
            print(f"  [{tag:7s}] {model_name}: {msg[:150]}")

    ready = llm_ok >= 1 and transcribe_ok >= 1
    print(f"\nResult: LLM OK={llm_ok}/{len(llm_list)}, Transcribe OK={transcribe_ok}/{len(trn_list)}")
    return 0 if ready else 2


if __name__ == "__main__":
    raise SystemExit(main())
