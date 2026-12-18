"""Gemini API pipelines with non-lite model discovery, repetition guard, templates, and streaming."""

from __future__ import annotations

import base64
import re
import shutil
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from google import genai

from src.audio_utils import format_duration, prepare_audio_for_api, split_audio_on_silence
from src.logging_setup import get_logger
from src.model_registry import get_available_models
from src.settings import (
    OUTPUT_DIR,
    TEMP_DIR,
    get_api_key,
    load_config,
    mark_processed,
    normalize_vocabulary,
)
from src.templates import CLEANUP_RULES, get_template

ProgressCallback = Callable[[dict[str, Any]], None]

_RETRY_DELAY_RE = re.compile(r"retry(?:Delay| in)\s*[:=]?\s*'?(\d+(?:\.\d+)?)\s*s", re.IGNORECASE)
_CONTINUITY_RE = re.compile(r"<CONTINUITY>(.*?)</CONTINUITY>", re.DOTALL | re.IGNORECASE)
_REPEAT_TAIL_RE = re.compile(r"(\S.{6,118}?\S)\s*(?:\1\s*){4,}")
_REPEAT_DEDUPE_RE = re.compile(r"(\S.{6,118}?\S)\s*(?:\1\s*){2,}")


class RepetitionLoopError(RuntimeError):
    """Raised when a model gets stuck repeating the same phrase consecutively."""


class EmptyStreamError(RuntimeError):
    """Raised when a streaming interaction finishes without producing any text."""


def _has_repetition_loop(text: str) -> bool:
    """Return True if the tail of streamed text contains 5+ consecutive repetitions of a phrase."""
    if len(text) < 60:
        return False
    return bool(_REPEAT_TAIL_RE.search(text[-900:]))


def _dedupe_repetitions(text: str) -> str:
    """Collapse any residual 4+ consecutive repetitions down to a single phrase."""
    return _REPEAT_DEDUPE_RE.sub(r"\1 ", text).strip()


def _notify(
    cb: ProgressCallback | None,
    stage: str,
    percent: int,
    message: str,
    chunk_index: int | None = None,
    chunk_total: int | None = None,
    live_preview: str | None = None,
) -> None:
    if cb is not None:
        cb(
            {
                "stage": stage,
                "percent": max(0, min(100, int(percent))),
                "message": message,
                "chunk_index": chunk_index,
                "chunk_total": chunk_total,
                "live_preview": live_preview,
            }
        )


def _classify_error(exc: Exception) -> tuple[str, bool, str]:
    """Return (code_label, is_retryable, short_detail)."""
    if isinstance(exc, RepetitionLoopError):
        return "REPETITION_LOOP", False, str(exc)
    if isinstance(exc, EmptyStreamError):
        return "EMPTY_STREAM", False, str(exc)

    msg = str(exc)
    lower = msg.lower()
    upper = msg.upper()
    short = msg.replace("\n", " ")[:240]

    if "429" in msg or "RESOURCE_EXHAUSTED" in upper or "QUOTA" in upper:
        is_daily = (
            "per day" in lower
            or "rpd" in lower
            or ("retry in" in lower and "h" in lower)
        )
        if is_daily:
            return "429_DAILY", False, short
        return "429", True, short
    if (
        "503" in msg
        or "UNAVAILABLE" in upper
        or "service_unavailable" in lower
        or "high demand" in lower
        or "overloaded" in lower
    ):
        return "503", True, short
    if (
        "504" in msg
        or "500" in msg
        or "INTERNAL" in upper
        or "stream error" in lower
        or "cancelled" in lower
    ):
        return "5xx", True, short
    if any(tok in lower for tok in ("timed out", "timeout", "remoteprotocol", "connection", "reset")):
        return "NETWORK", True, short
    if "401" in msg or "403" in msg or "API_KEY" in upper or "PERMISSION" in upper:
        return "AUTH", False, short
    if "400" in msg or "INVALID_ARGUMENT" in upper:
        return "400", False, short
    return "ERR", False, short


def _friendly_api_error(exc: Exception) -> RuntimeError:
    if isinstance(exc, (RepetitionLoopError, EmptyStreamError)):
        return exc
    code, _, short = _classify_error(exc)
    if code == "429_DAILY":
        return RuntimeError(
            f"سهمیه روزانه رایگان این مدل پر شده است (429 Daily Quota). "
            f"از مدل دیگری استفاده کنید یا گزینه سوئیچ خودکار (Auto-Fallback) را روشن بگذارید. جزئیات: {short}"
        )
    if code == "429":
        return RuntimeError(
            f"محدودیت نرخ یا سهمیه Gemini API (خطای 429) پر شد. "
            f"چند لحظه صبر کنید یا از حالت ترکیبی با Transcribe استفاده کنید. جزئیات: {short}"
        )
    if code in {"503", "5xx"}:
        return RuntimeError(
            f"سرور جمنای موقتاً در دسترس نیست ({code}). چند لحظه بعد دوباره امتحان کنید. جزئیات: {short}"
        )
    if code == "NETWORK":
        return RuntimeError(
            f"خطای شبکه یا تایم‌اوت در ارتباط با جمنای ({short}). اتصال اینترنت/VPN را بررسی کنید."
        )
    if code == "AUTH":
        return RuntimeError(
            "احراز هویت کلید Gemini API ناموفق بود. کلید فایل .env و اتصال VPN (در صورت نیاز) را بررسی کنید."
        )
    return RuntimeError(f"خطا در ارتباط با Gemini API ({code}): {short}")


def _call_with_retry(
    fn: Callable[[], Any],
    cb: ProgressCallback | None = None,
    stage: str = "api",
    percent: int = 0,
    chunk_index: int | None = None,
    chunk_total: int | None = None,
    max_attempts: int = 4,
) -> Any:
    logger = get_logger()
    attempts = max(1, int(max_attempts))
    rate_delays = (20, 45, 75)
    server_delays = (5, 15, 30)

    for attempt in range(attempts):
        try:
            return fn()
        except Exception as exc:
            code, retryable, short = _classify_error(exc)
            logger.warning(
                "[%s] خطای API (%s) در تلاش %d از %d: %s",
                stage,
                code,
                attempt + 1,
                attempts,
                short,
            )
            if not retryable or attempt >= attempts - 1:
                raise _friendly_api_error(exc) from exc

            if code == "429":
                m = _RETRY_DELAY_RE.search(str(exc))
                wait_sec = (
                    min(90, max(10, int(float(m.group(1))) + 2))
                    if m
                    else rate_delays[min(attempt, len(rate_delays) - 1)]
                )
                reason = "محدودیت نرخ (429)"
            elif code == "NETWORK":
                wait_sec = server_delays[min(attempt, len(server_delays) - 1)]
                reason = "قطع یا تایم‌اوت ارتباط"
            else:
                wait_sec = server_delays[min(attempt, len(server_delays) - 1)]
                reason = f"شلوغی موقت سرور ({code})"

            _notify(
                cb,
                stage,
                percent,
                f"{reason}؛ انتظار {wait_sec} ثانیه پیش از تلاش {attempt + 2} از {attempts}...",
                chunk_index=chunk_index,
                chunk_total=chunk_total,
            )
            time.sleep(wait_sec)
            _notify(
                cb,
                stage,
                percent,
                f"در حال تلاش مجدد ({attempt + 2} از {attempts})...",
                chunk_index=chunk_index,
                chunk_total=chunk_total,
            )

    raise RuntimeError("تلاش مجدد ناموفق بود.")


def _run_with_model_fallback(
    primary_model: str,
    fallback_order: list[str],
    auto_fallback: bool,
    run_for_model: Callable[[str, float | None], Any],
    cb: ProgressCallback | None,
    stage: str,
    percent: int,
    chunk_index: int | None = None,
    chunk_total: int | None = None,
) -> tuple[Any, str]:
    """Execute run_for_model(model, temperature), switching cleanly on quota/server/loop errors."""
    logger = get_logger()
    candidates = [primary_model]
    if auto_fallback:
        candidates.extend(m for m in fallback_order if m != primary_model)

    last_exc: Exception | None = None
    next_temp: float | None = None

    for idx, model_name in enumerate(candidates):
        try:
            return run_for_model(model_name, next_temp), model_name
        except Exception as exc:
            last_exc = exc
            root_exc = exc.__cause__ if exc.__cause__ is not None else exc
            code, _, _ = _classify_error(root_exc)
            can_fallback = code in {
                "429_DAILY",
                "429",
                "503",
                "5xx",
                "NETWORK",
                "REPETITION_LOOP",
                "EMPTY_STREAM",
            }
            if code == "REPETITION_LOOP":
                next_temp = 0.25
            if not can_fallback or idx >= len(candidates) - 1:
                raise
            next_model = candidates[idx + 1]
            logger.warning(
                "مدل %s ناموفق بود (%s)؛ سوئیچ خودکار به %s...",
                model_name,
                code,
                next_model,
            )
            _notify(
                cb,
                stage,
                percent,
                f"مدل {model_name} در دسترس نبود یا دچار تکرار شد ({code})؛ سوئیچ خودکار به {next_model}...",
                chunk_index=chunk_index,
                chunk_total=chunk_total,
            )

    raise last_exc or RuntimeError("همه مدل‌ها با خطا مواجه شدند.")


def _upload_and_wait(client: genai.Client, file_path: Path, mime_type: str) -> Any:
    logger = get_logger()
    size_mb = file_path.stat().st_size / (1024 * 1024)
    logger.info("شروع آپلود فایل به جمنای: %s (%.2f MB)", file_path.name, size_mb)
    uploaded = client.files.upload(file=str(file_path), config={"mime_type": mime_type})
    deadline = time.time() + 180
    while time.time() < deadline:
        state_obj = getattr(uploaded, "state", None)
        state_str = str(getattr(state_obj, "name", state_obj) or "").upper()
        if not state_str or "ACTIVE" in state_str:
            logger.info("فایل در سرور جمنای آماده پردازش شد: %s", getattr(uploaded, "name", ""))
            return uploaded
        if "FAILED" in state_str:
            raise RuntimeError(f"پردازش فایل آپلودشده در سرور جمنای ناموفق بود: {file_path.name}")
        time.sleep(2)
        uploaded = client.files.get(name=uploaded.name)
    return uploaded


def _safe_delete_file(client: genai.Client, uploaded: Any) -> None:
    name = getattr(uploaded, "name", None)
    if name:
        try:
            client.files.delete(name=name)
            get_logger().info("فایل موقت از سرور جمنای پاک شد: %s", name)
        except Exception:
            pass


def _extract_text(interaction: Any) -> str:
    output_text = getattr(interaction, "output_text", None)
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()

    chunks: list[str] = []
    for step in getattr(interaction, "steps", None) or []:
        if getattr(step, "type", None) == "model_output":
            for item in getattr(step, "content", None) or []:
                text_val = getattr(item, "text", None)
                if isinstance(text_val, str) and text_val.strip():
                    chunks.append(text_val.strip())
    return "\n".join(chunks).strip()


def _stream_interaction(
    client: genai.Client,
    model: str,
    input_payload: Any,
    cb: ProgressCallback | None,
    stage: str,
    start_pct: int,
    end_pct: int,
    expected_chars: int,
    status_prefix: str,
    chunk_index: int | None = None,
    chunk_total: int | None = None,
    temperature: float | None = None,
) -> str:
    """Stream text deltas from Gemini Interactions API with repetition-loop circuit breaker."""
    logger = get_logger()
    parts: list[str] = []
    total_chars = 0
    chars_since_loop_check = 0
    last_emit = 0.0
    safe_expected = max(300, expected_chars)

    kwargs: dict[str, Any] = {
        "model": model,
        "input": input_payload,
        "stream": True,
        "store": False,
    }
    if temperature is not None:
        kwargs["generation_config"] = {"temperature": float(temperature)}

    stream = client.interactions.create(**kwargs)
    completed = False

    try:
        for event in stream:
            ev_type = getattr(event, "event_type", None)
            if ev_type == "step.delta":
                delta = getattr(event, "delta", None)
                if getattr(delta, "type", None) == "text":
                    chunk_str = getattr(delta, "text", "") or ""
                    if chunk_str:
                        parts.append(chunk_str)
                        total_chars += len(chunk_str)
                        chars_since_loop_check += len(chunk_str)

                        now = time.monotonic()
                        if chars_since_loop_check >= 300 or now - last_emit >= 0.6:
                            chars_since_loop_check = 0
                            tail = "".join(parts[-25:])
                            if _has_repetition_loop(tail):
                                logger.warning("تشخیص حلقه تکرار در خروجی مدل %s؛ قطع استریم...", model)
                                raise RepetitionLoopError(f"تشخیص حلقه تکرار در خروجی مدل {model}")

                        if now - last_emit >= 0.6:
                            last_emit = now
                            ratio = min(0.95, max(0.05, total_chars / safe_expected))
                            pct = int(start_pct + (end_pct - start_pct) * ratio)
                            preview = "".join(parts)[-650:]
                            _notify(
                                cb,
                                stage,
                                pct,
                                f"{status_prefix} ({total_chars:,} کاراکتر دریافت شد)...",
                                chunk_index=chunk_index,
                                chunk_total=chunk_total,
                                live_preview=preview,
                            )
            elif ev_type == "error":
                err_obj = getattr(event, "error", None)
                err_code = getattr(err_obj, "code", None) or ""
                err_msg = getattr(err_obj, "message", None) or str(err_obj or "stream error")
                logger.warning(
                    "رویداد خطا در استریم %s (%s): %s",
                    model,
                    err_code or "stream",
                    str(err_msg)[:200],
                )
                raise RuntimeError(f"Stream error ({err_code or '503'}): {err_msg}")
            elif ev_type == "interaction.cancelled":
                logger.warning("استریم %s توسط سرور لغو شد (interaction.cancelled).", model)
                raise RuntimeError("503 Interaction stream cancelled by server")
            elif ev_type == "interaction.completed":
                completed = True
                interaction_obj = getattr(event, "interaction", None)
                status = str(getattr(interaction_obj, "status", "") or "").lower()
                if status in {"failed", "cancelled"}:
                    raise RuntimeError(f"503 Interaction ended with status={status}")
                usage = getattr(interaction_obj, "usage", None)
                if usage is not None:
                    logger.info(
                        "استریم %s کامل شد | توکن‌ها: %s",
                        model,
                        getattr(usage, "total_tokens", "?"),
                    )
                if not parts and interaction_obj is not None:
                    fallback_txt = _extract_text(interaction_obj)
                    if fallback_txt:
                        parts.append(fallback_txt)
    finally:
        close_fn = getattr(stream, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass

    full_text = _dedupe_repetitions("".join(parts))
    if not full_text:
        logger.warning("استریم مدل %s بدون خروجی متنی پایان یافت (completed=%s).", model, completed)
        raise EmptyStreamError(f"مدل {model} خروجی متنی برنگرداند (completed={completed}).")
    _notify(
        cb,
        stage,
        end_pct,
        f"{status_prefix} — کامل شد ({len(full_text):,} کاراکتر).",
        chunk_index=chunk_index,
        chunk_total=chunk_total,
        live_preview=full_text[-650:],
    )
    return full_text


def _build_context_block(
    meeting_context: str,
    speaker_hints: str,
    custom_vocabulary: list[str],
    enable_diarization: bool,
) -> str:
    lines: list[str] = []
    if meeting_context.strip():
        lines.append(f"- **موضوع و کانتکست جلسه:** {meeting_context.strip()}")
    if speaker_hints.strip():
        lines.append(f"- **راهنمای گویندگان / اسامی احتمالی:** {speaker_hints.strip()}")
    if custom_vocabulary:
        lines.append(
            "- **واژه‌نامه و اصطلاحات تخصصی (املای دقیق این واژه‌ها را حفظ کن):** "
            + "، ".join(custom_vocabulary)
        )
    if enable_diarization:
        lines.append(
            "- **تفکیک گویندگان:** گویندگان را در کل جلسه با برچسب‌های یکدست و ثابت مشخص کن "
            "(اگر اسم واقعی گوینده در گفتگو گفته شد یا در راهنما بود از نام واقعی مثل «سارا» یا «رضا» استفاده کن، "
            "وگرنه برچسب یکدست مثل «گوینده ۱»، «گوینده ۲» بده و از تغییر شماره گوینده در طول متن جلوگیری کن)."
        )
    return "\n".join(lines)


def _build_unified_single_prompt(config: dict[str, Any]) -> str:
    tpl = get_template(config.get("template"))
    context_block = _build_context_block(
        meeting_context=str(config.get("meeting_context") or ""),
        speaker_hints=str(config.get("speaker_hints") or ""),
        custom_vocabulary=normalize_vocabulary(config.get("custom_vocabulary")),
        enable_diarization=bool(config.get("enable_diarization", True)),
    )
    if tpl["skip_synthesis"]:
        return (
            "شما یک ویراستار حرفه‌ای پیاده‌سازی صوت به متن فارسی هستید.\n"
            "فایل صوتی پیوست را با دقت بالا به فارسی روان و بدون خلاصه‌سازی پیاده‌سازی کنید.\n\n"
            f"{context_block}\n\n"
            f"قواعد ویرایش:\n{CLEANUP_RULES}\n\n"
            "خروجی:\n"
            "## متن کامل و ویرایش‌شده گفتگو (با تفکیک گویندگان)\n"
            "(هر نوبت صحبت در خط جداگانه به شکل `**گوینده:** متن`)"
        )

    return (
        "شما یک دستیار حرفه‌ای مستندسازی و مدیریت دانش جلسات به زبان فارسی هستید.\n"
        "فایل صوتی پیوست مربوط به یک جلسه یا گفتگو (غالباً فارسی یا فارسی با اصطلاحات انگلیسی) است.\n"
        "لطفاً با دقت بالا به کل صدا گوش دهید و خروجی را دقیقاً به فرمت Markdown زیر و آماده کپی در ChatGPT بنویسید:\n\n"
        f"{context_block}\n\n"
        f"قواعد نگارش:\n{CLEANUP_RULES}\n\n"
        "ساختار اجباری خروجی:\n"
        f"{tpl['sections_prompt']}\n\n"
        "## متن کامل و ویرایش‌شده گفتگو (با تفکیک گویندگان)\n"
        "(متن کامل گفتگو به ترتیب زمانی، با تفکیک شفاف هر گوینده به شکل `**گوینده:** متن`)"
    )


def _build_unified_chunk_prompt(
    chunk: dict[str, Any],
    total_chunks: int,
    config: dict[str, Any],
    continuity_summary: str,
    overlap_seconds: int,
) -> str:
    context_block = _build_context_block(
        meeting_context=str(config.get("meeting_context") or ""),
        speaker_hints=str(config.get("speaker_hints") or ""),
        custom_vocabulary=normalize_vocabulary(config.get("custom_vocabulary")),
        enable_diarization=bool(config.get("enable_diarization", True)),
    )
    continuity_block = ""
    if chunk["index"] > 1 and continuity_summary:
        continuity_block = (
            "\n**وضعیت و گویندگان قطعه‌های قبلی (بسیار مهم برای ثبات نام گوینده‌ها):**\n"
            f"{continuity_summary}\n"
            f"- این قطعه حدود {overlap_seconds} ثانیه هم‌پوشانی صوتی با انتهای قطعه قبلی دارد؛ "
            "از جملات ابتدایی برای تطبیق دقیق صدا و نام گوینده‌ها با قطعه قبل استفاده کن، "
            "اما جملاتی که دقیقاً در انتهای قطعه قبل آورده شده‌اند را دوباره تکرار نکن.\n"
        )

    return (
        f"شما در حال پیاده‌سازی **بخش {chunk['index']} از {total_chunks}** یک جلسه طولانی هستید "
        f"(بازه زمانی {format_duration(chunk['start'])} تا {format_duration(chunk['end'])}).\n"
        "لطفاً کل صحبت‌های شنیده‌شده در این قطعه صوتی را به صورت کامل، دقیق و بدون خلاصه‌کردن، "
        "به فارسی روان و با حفظ اصطلاحات تخصصی/انگلیسی پیاده‌سازی کنید.\n\n"
        f"{context_block}\n"
        f"قواعد ویرایش:\n{CLEANUP_RULES}\n"
        f"{continuity_block}\n"
        "قالب خروجی این بخش:\n"
        "- هر نوبت صحبت را در یک پاراگراف به شکل `**نام یا شماره گوینده:** متن کامل صحبت` بنویس.\n"
        "- هیچ عنوان اضافه مثل «خلاصه» در این مرحله ننویس؛ فقط متن کامل گفتگو را بده.\n"
        "- دقیقاً در انتهای پاسخ، یک بلوک کوچک با تگ `<CONTINUITY>` و `</CONTINUITY>` اضافه کن که شامل:\n"
        "  ۱) فهرست برچسب گویندگان این بخش و نقش/ویژگی کوتاه هرکدام\n"
        "  ۲) ۲ جمله پایانی این بخش برای اتصال دقیق به بخش بعدی."
    )


def _build_synthesis_prompt(full_transcript: str, config: dict[str, Any]) -> str:
    tpl = get_template(config.get("template"))
    context_block = _build_context_block(
        meeting_context=str(config.get("meeting_context") or ""),
        speaker_hints=str(config.get("speaker_hints") or ""),
        custom_vocabulary=normalize_vocabulary(config.get("custom_vocabulary")),
        enable_diarization=False,
    )
    return (
        "شما یک تحلیلگر ارشد مدیریت دانش و تولید محتوا به زبان فارسی هستید.\n"
        f"در ادامه متن کامل یک جلسه آمده است. لطفاً فقط بخش‌های تحلیلی قالب «{tpl['label']}» را "
        "با کیفیت بالا، دقیق و آماده کپی در ChatGPT تدوین کنید (نیازی به تکرار متن کامل گفتگو نیست، چون بعداً ضمیمه می‌شود). "
        "غلط‌های آوایی واضح متن خام را بر اساس بافت گفتگو و بدون حدس‌زدن یا ساختن اطلاعات جدید به‌صورت بی‌سروصدا اصلاح کن "
        "و در خلاصه مدیریتی هیچ اظهار نظر فراداده‌ای درباره کیفیت ASR یا رسمی نبودن لحن نیاور:\n\n"
        f"{context_block}\n\n"
        f"قواعد نگارش:\n{CLEANUP_RULES}\n\n"
        "ساختار اجباری خروجی:\n"
        f"{tpl['sections_prompt']}\n\n"
        f"متن کامل گفتگو:\n\n{full_transcript}"
    )


def _build_refine_single_prompt(
    chunk_transcripts: list[dict[str, Any]],
    config: dict[str, Any],
) -> str:
    tpl = get_template(config.get("template"))
    context_block = _build_context_block(
        meeting_context=str(config.get("meeting_context") or ""),
        speaker_hints=str(config.get("speaker_hints") or ""),
        custom_vocabulary=normalize_vocabulary(config.get("custom_vocabulary")),
        enable_diarization=bool(config.get("enable_diarization", True)),
    )
    sections = [
        f"### قطعه {item['index']} ({format_duration(item['start'])} تا {format_duration(item['end'])})\n{item['text']}"
        for item in chunk_transcripts
    ]
    joined = "\n\n---\n\n".join(sections)

    if tpl["skip_synthesis"]:
        return (
            "شما یک ویراستار حرفه‌ای متون فارسی جلسات هستید.\n"
            "متن‌های زیر خروجی خام مدل گفتار به متن (ASR) هستند. بخش‌های هم‌پوشانی بین قطعه‌ها را یکپارچه کن، "
            "برچسب گویندگان را در کل متن یکدست کن، غلط‌های املایی و آوایی واضح را بر اساس بافت جمله و بدون ساختن محتوای جدید "
            "به‌صورت بی‌سروصدا اصلاح کن و فقط متن کامل و تمیز گفتگو را خروجی بده.\n\n"
            f"{context_block}\n\n"
            f"قواعد ویرایش:\n{CLEANUP_RULES}\n\n"
            "## متن کامل و ویرایش‌شده گفتگو (با تفکیک گویندگان)\n\n"
            f"متن خام:\n\n{joined}"
        )

    return (
        "شما یک ویراستار و تحلیلگر حرفه‌ای جلسات فارسی هستید.\n"
        f"متن‌های زیر خروجی خام مدل گفتار به متن (ASR) هستند. لطفاً هم‌پوشانی‌های احتمالی را یکپارچه کنید، "
        "غلط‌های املایی و آوایی واضح را بر اساس بافت جمله، کانتکست و واژه‌نامه (بدون ساختن اطلاعات جدید) بی‌سروصدا اصلاح کنید، "
        "برچسب گویندگان را در کل جلسه یکدست کنید، در خلاصه مدیریتی از گلایه درباره کیفیت ASR یا رسمی نبودن گفتگو پرهیز کنید، "
        f"و خروجی را دقیقاً مطابق قالب «{tpl['label']}» (آماده کپی در ChatGPT) ارائه دهید:\n\n"
        f"{context_block}\n\n"
        f"قواعد ویرایش:\n{CLEANUP_RULES}\n\n"
        "ساختار اجباری خروجی:\n"
        f"{tpl['sections_prompt']}\n\n"
        "## متن کامل و ویرایش‌شده گفتگو (با تفکیک گویندگان)\n\n"
        f"متن خام:\n\n{joined}"
    )


def _build_refine_chunk_prompt(
    chunk_item: dict[str, Any],
    total_chunks: int,
    config: dict[str, Any],
    continuity_summary: str,
    overlap_seconds: int,
) -> str:
    context_block = _build_context_block(
        meeting_context=str(config.get("meeting_context") or ""),
        speaker_hints=str(config.get("speaker_hints") or ""),
        custom_vocabulary=normalize_vocabulary(config.get("custom_vocabulary")),
        enable_diarization=bool(config.get("enable_diarization", True)),
    )
    continuity_block = ""
    if chunk_item["index"] > 1 and continuity_summary:
        continuity_block = (
            "\n**نگاشت گویندگان و پایان بخش قبلی (برای یکدست‌سازی شماره گوینده‌ها):**\n"
            f"{continuity_summary}\n"
            f"- بخش اول این قطعه حدود {overlap_seconds} ثانیه هم‌پوشانی با پایان قطعه قبل دارد؛ "
            "شماره/نام گوینده‌های `spk_*` این قطعه را با قطعه قبل تطبیق بده و جملات تکراری مرز هم‌پوشانی را حذف کن.\n"
        )
    return (
        f"شما در حال ویرایش و یکدست‌سازی **قطعه {chunk_item['index']} از {total_chunks}** متن خام ASR یک جلسه هستید.\n"
        f"{context_block}\n"
        f"قواعد ویرایش:\n{CLEANUP_RULES}\n"
        f"{continuity_block}\n"
        "لطفاً متن زیر را بدون حذف محتوا، با املای درست اصطلاحات فارسی/انگلیسی و برچسب یکدست `**گوینده:** متن` بازنویسی کن. "
        "فقط متن کامل ویرایش‌شده این قطعه را خروجی بده و در پایان یک بلوک `<CONTINUITY>...</CONTINUITY>` شامل نگاشت گویندگان و ۲ جمله آخر اضافه کن.\n\n"
        f"متن خام این قطعه:\n\n{chunk_item['text']}"
    )


def _strip_continuity(raw_text: str) -> tuple[str, str]:
    match = _CONTINUITY_RE.search(raw_text)
    if match:
        continuity = match.group(1).strip()
        cleaned = _CONTINUITY_RE.sub("", raw_text).strip()
        return _dedupe_repetitions(cleaned), continuity
    cleaned = _dedupe_repetitions(raw_text)
    return cleaned, cleaned[-450:] if cleaned else ""


_RAW_FALLBACK_BANNER = (
    "> ⚠️ مرحله خلاصه‌سازی و ویراستاری به دلیل در دسترس نبودن موقت مدل‌های متنی انجام نشد؛ "
    "متن کامل پیاده‌سازی‌شده زیر حفظ شده است."
)


def _raw_transcribe_fallback(
    chunk_results: list[dict[str, Any]],
    transcribe_model: str,
    exc: Exception,
) -> tuple[str, str]:
    get_logger().error("تمام مدل‌های ویراستاری ناموفق بودند؛ ذخیره متن خام پیاده‌سازی‌شده: %s", exc)
    if len(chunk_results) > 1:
        raw_sections = "\n\n---\n\n".join(
            f"### بخش {item['index']} ({format_duration(item['start'])} تا {format_duration(item['end'])})\n\n{item['text']}"
            for item in chunk_results
        )
    else:
        raw_sections = chunk_results[0]["text"] if chunk_results else ""
    fallback_body = (
        f"{_RAW_FALLBACK_BANNER}\n\n"
        "## متن کامل پیاده‌سازی‌شده (خام)\n\n"
        f"{raw_sections}"
    )
    return fallback_body, f"{transcribe_model} (بدون خلاصه‌سازی)"


def _get_non_lite_orders() -> tuple[list[str], list[str]]:
    avail = get_available_models(force_refresh=False)
    llm_order = [m for m in avail.get("llm_models", []) if "lite" not in m.lower()]
    if not llm_order:
        llm_order = ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.7-flash"]
    trn_order = list(avail.get("transcribe_models", [])) or ["gemini-3.5-transcribe", "gemini-transcribe-1"]
    return llm_order, trn_order


def _run_unified_mode(
    api_key: str,
    prepared_path: Path,
    mime_type: str,
    duration: float,
    job_temp_dir: Path,
    config: dict[str, Any],
    cb: ProgressCallback | None,
) -> tuple[str, str]:
    logger = get_logger()
    llm_order, _ = _get_non_lite_orders()
    llm_model = str(config.get("llm_model") or llm_order[0])
    if "lite" in llm_model.lower():
        llm_model = llm_order[0]
    auto_fallback = bool(config.get("auto_fallback", True))
    tpl = get_template(config.get("template"))
    overlap_seconds = int(config.get("overlap_seconds", 15))
    chunk_delay = int(config.get("chunk_delay_seconds", 3))
    unified_max_sec = float(
        config.get("unified_max_chunk_sec")
        or max(10, int(config.get("unified_chunk_minutes", 12)) * 60)
    )

    client = genai.Client(
        api_key=api_key,
        http_options={"timeout": 300_000, "retry_options": {"attempts": 1}},
    )

    if duration <= unified_max_sec:
        _notify(cb, "upload", 12, f"در حال آپلود فایل صوتی به جمنای ({llm_model})...")
        uploaded = _call_with_retry(
            lambda: _upload_and_wait(client, prepared_path, mime_type),
            cb,
            "upload",
            14,
        )
        try:
            prompt = _build_unified_single_prompt(config)
            _notify(cb, "analyze", 20, f"در حال شنیدن و تولید یادداشت با {llm_model}...")
            text, used_llm = _run_with_model_fallback(
                primary_model=llm_model,
                fallback_order=llm_order,
                auto_fallback=auto_fallback,
                run_for_model=lambda m, temp: _call_with_retry(
                    lambda: _stream_interaction(
                        client=client,
                        model=m,
                        input_payload=[
                            {"type": "text", "text": prompt},
                            {
                                "type": "audio",
                                "uri": uploaded.uri,
                                "mime_type": uploaded.mime_type or mime_type,
                            },
                        ],
                        cb=cb,
                        stage="analyze",
                        start_pct=20,
                        end_pct=96,
                        expected_chars=int(duration * 18) + 1200,
                        status_prefix=f"در حال نگارش زنده با {m}",
                        temperature=temp,
                    ),
                    cb,
                    "analyze",
                    20,
                    max_attempts=2 if (auto_fallback and len(llm_order) > 1 and m != llm_order[-1]) else 4,
                ),
                cb=cb,
                stage="analyze",
                percent=20,
            )
            if not text:
                raise RuntimeError("مدل خروجی متنی برنگرداند.")
            if tpl["skip_synthesis"] and "## متن کامل و ویرایش‌شده گفتگو" not in text:
                text = "## متن کامل و ویرایش‌شده گفتگو (با تفکیک گویندگان)\n\n" + text
            return text, used_llm
        finally:
            _safe_delete_file(client, uploaded)

    _notify(
        cb,
        "split",
        10,
        f"فایل طولانی ({format_duration(duration)}) در حال تقسیم هوشمند روی نقاط سکوت...",
    )
    chunks = split_audio_on_silence(
        prepared_path,
        job_temp_dir / "chunks",
        max_chunk_sec=unified_max_sec,
        search_window_sec=min(150.0, unified_max_sec * 0.35),
        overlap_sec=min(float(overlap_seconds), unified_max_sec * 0.2),
    )
    total_chunks = len(chunks)
    logger.info("حالت یکپارچه چندتکه‌ای فعال شد: %d قطعه برای فایل %s", total_chunks, format_duration(duration))

    transcript_parts: list[str] = []
    continuity_summary = ""
    active_llm_model = llm_model
    used_models: list[str] = []
    chunk_span = 66.0 / total_chunks  # progress range 16 -> 82

    for idx_pos, chunk in enumerate(chunks):
        c_idx = chunk["index"]
        c_dur = max(1.0, chunk["end"] - chunk["start"])
        c_start_pct = int(16 + idx_pos * chunk_span)
        c_upload_end = int(c_start_pct + chunk_span * 0.18)
        c_end_pct = int(16 + (idx_pos + 1) * chunk_span)

        _notify(
            cb,
            "upload",
            c_start_pct,
            f"آپلود قطعه {c_idx} از {total_chunks} ({format_duration(chunk['start'])} تا {format_duration(chunk['end'])})...",
            chunk_index=c_idx,
            chunk_total=total_chunks,
        )
        uploaded = _call_with_retry(
            lambda c=chunk: _upload_and_wait(client, c["path"], c["mime_type"]),
            cb,
            "upload",
            c_start_pct,
            chunk_index=c_idx,
            chunk_total=total_chunks,
        )
        try:
            prompt = _build_unified_chunk_prompt(
                chunk=chunk,
                total_chunks=total_chunks,
                config=config,
                continuity_summary=continuity_summary,
                overlap_seconds=overlap_seconds,
            )
            raw_chunk_text, active_llm_model = _run_with_model_fallback(
                primary_model=active_llm_model,
                fallback_order=llm_order,
                auto_fallback=auto_fallback,
                run_for_model=lambda m, temp, u=uploaded, c=chunk, p=prompt: _call_with_retry(
                    lambda: _stream_interaction(
                        client=client,
                        model=m,
                        input_payload=[
                            {"type": "text", "text": p},
                            {
                                "type": "audio",
                                "uri": u.uri,
                                "mime_type": u.mime_type or c["mime_type"],
                            },
                        ],
                        cb=cb,
                        stage="analyze",
                        start_pct=c_upload_end,
                        end_pct=c_end_pct,
                        expected_chars=int(c_dur * 15) + 400,
                        status_prefix=f"پیاده‌سازی قطعه {c_idx} از {total_chunks} ({m})",
                        chunk_index=c_idx,
                        chunk_total=total_chunks,
                        temperature=temp,
                    ),
                    cb,
                    "analyze",
                    c_upload_end,
                    chunk_index=c_idx,
                    chunk_total=total_chunks,
                    max_attempts=2 if (auto_fallback and len(llm_order) > 1 and m != llm_order[-1]) else 4,
                ),
                cb=cb,
                stage="analyze",
                percent=c_upload_end,
                chunk_index=c_idx,
                chunk_total=total_chunks,
            )
            if active_llm_model not in used_models:
                used_models.append(active_llm_model)
            clean_chunk, continuity_summary = _strip_continuity(raw_chunk_text)
            if clean_chunk:
                transcript_parts.append(
                    f"### بخش {c_idx} ({format_duration(chunk['start'])} تا {format_duration(chunk['end'])})\n\n{clean_chunk}"
                )
        finally:
            _safe_delete_file(client, uploaded)

        if idx_pos < total_chunks - 1 and chunk_delay > 0:
            _notify(
                cb,
                "pace",
                c_end_pct,
                f"مکث {chunk_delay} ثانیه‌ای پیش از قطعه بعدی برای رعایت نرخ API...",
                chunk_index=c_idx,
                chunk_total=total_chunks,
            )
            time.sleep(chunk_delay)

    full_transcript = "\n\n".join(transcript_parts).strip()
    if not full_transcript:
        raise RuntimeError("متنی از قطعات صوتی استخراج نشد.")

    if tpl["skip_synthesis"]:
        return (
            "## متن کامل و ویرایش‌شده گفتگو (با تفکیک گویندگان)\n\n" + full_transcript,
            " / ".join(used_models) or active_llm_model,
        )

    _notify(cb, "synthesize", 83, f"جمع‌بندی نهایی با قالب «{tpl['label']}» ({active_llm_model})...")
    synth_prompt = _build_synthesis_prompt(full_transcript, config)
    analysis_md, synth_model = _run_with_model_fallback(
        primary_model=active_llm_model,
        fallback_order=llm_order,
        auto_fallback=auto_fallback,
        run_for_model=lambda m, temp: _call_with_retry(
            lambda: _stream_interaction(
                client=client,
                model=m,
                input_payload=synth_prompt,
                cb=cb,
                stage="synthesize",
                start_pct=83,
                end_pct=97,
                expected_chars=2400,
                status_prefix=f"تدوین خلاصه نهایی ({m})",
                temperature=temp,
            ),
            cb,
            "synthesize",
            83,
            max_attempts=2 if (auto_fallback and len(llm_order) > 1 and m != llm_order[-1]) else 4,
        ),
        cb=cb,
        stage="synthesize",
        percent=83,
    )
    if synth_model not in used_models:
        used_models.append(synth_model)
    final_md = (
        f"{analysis_md}\n\n"
        "## متن کامل و ویرایش‌شده گفتگو (با تفکیک گویندگان)\n\n"
        f"{full_transcript}"
    )
    return final_md, " / ".join(used_models) or synth_model


def _run_transcribe_then_refine_mode(
    api_key: str,
    prepared_path: Path,
    mime_type: str,
    duration: float,
    job_temp_dir: Path,
    config: dict[str, Any],
    cb: ProgressCallback | None,
) -> tuple[str, str]:
    llm_order, trn_order = _get_non_lite_orders()
    transcribe_model = str(config.get("transcribe_model") or trn_order[0])
    llm_model = str(config.get("llm_model") or llm_order[0])
    if "lite" in llm_model.lower():
        llm_model = llm_order[0]
    auto_fallback = bool(config.get("auto_fallback", True))
    tpl = get_template(config.get("template"))
    language_code = str(config.get("language_code") or "fa-IR").strip()
    enable_diarization = bool(config.get("enable_diarization", True))
    chunk_minutes = int(config.get("chunk_minutes", 13))
    overlap_seconds = int(config.get("overlap_seconds", 15))
    chunk_delay = int(config.get("chunk_delay_seconds", 3))
    custom_vocab = normalize_vocabulary(config.get("custom_vocabulary"))

    max_chunk_sec = float(config.get("transcribe_max_chunk_sec") or (chunk_minutes * 60))
    if enable_diarization and duration > max_chunk_sec:
        _notify(cb, "split", 10, f"تقسیم هوشمند فایل بالای {chunk_minutes} دقیقه روی نقاط سکوت...")
        chunks = split_audio_on_silence(
            prepared_path,
            job_temp_dir / "chunks",
            max_chunk_sec=max_chunk_sec,
            search_window_sec=min(150.0, max_chunk_sec * 0.35),
            overlap_sec=min(float(overlap_seconds), max_chunk_sec * 0.2),
        )
    else:
        chunks = [
            {
                "path": prepared_path,
                "mime_type": mime_type,
                "start": 0.0,
                "end": duration,
                "index": 1,
                "has_overlap": False,
            }
        ]

    beta_client = genai.Client(
        api_key=api_key,
        http_options={"api_version": "v1beta", "timeout": 300_000, "retry_options": {"attempts": 1}},
    )

    transcription_config: dict[str, Any] = {}
    if language_code:
        transcription_config["language_codes"] = [language_code]

    # Never combine custom_vocabulary with diarization_mode/timestamp_granularities (API returns 400).
    if enable_diarization:
        transcription_config["mode"] = {
            "type": "verbatim",
            "diarization_mode": "speaker",
        }
    else:
        transcription_config["mode"] = "smart"
        if custom_vocab:
            transcription_config["custom_vocabulary"] = custom_vocab

    chunk_results: list[dict[str, Any]] = []
    total_chunks = len(chunks)
    asr_span = 40.0 / total_chunks  # progress 15 -> 55
    active_transcribe_model = transcribe_model

    for idx_pos, chunk in enumerate(chunks):
        c_idx = chunk["index"]
        c_start = int(15 + idx_pos * asr_span)
        c_end = int(15 + (idx_pos + 1) * asr_span)
        _notify(
            cb,
            "transcribe",
            c_start,
            f"پیاده‌سازی گفتار به متن قطعه {c_idx} از {total_chunks} با {active_transcribe_model}...",
            chunk_index=c_idx,
            chunk_total=total_chunks,
        )
        uploaded = _call_with_retry(
            lambda c=chunk: _upload_and_wait(beta_client, c["path"], c["mime_type"]),
            cb,
            "transcribe",
            c_start,
            chunk_index=c_idx,
            chunk_total=total_chunks,
        )
        try:
            interaction, active_transcribe_model = _run_with_model_fallback(
                primary_model=active_transcribe_model,
                fallback_order=trn_order,
                auto_fallback=auto_fallback,
                run_for_model=lambda m, _temp, u=uploaded, c=chunk: _call_with_retry(
                    lambda: beta_client.interactions.create(
                        model=m,
                        input=[
                            {
                                "type": "audio",
                                "uri": u.uri,
                                "mime_type": u.mime_type or c["mime_type"],
                            }
                        ],
                        generation_config={"transcription_config": transcription_config},
                        store=False,
                    ),
                    cb,
                    "transcribe",
                    c_start,
                    chunk_index=c_idx,
                    chunk_total=total_chunks,
                ),
                cb=cb,
                stage="transcribe",
                percent=c_start,
                chunk_index=c_idx,
                chunk_total=total_chunks,
            )
            chunk_text = _extract_text(interaction) or "(در این قطعه گفتاری تشخیص داده نشد)"
            chunk_results.append({**chunk, "text": chunk_text})
            _notify(
                cb,
                "transcribe",
                c_end,
                f"قطعه {c_idx} از {total_chunks} پیاده‌سازی شد.",
                chunk_index=c_idx,
                chunk_total=total_chunks,
                live_preview=chunk_text[-650:],
            )
        finally:
            _safe_delete_file(beta_client, uploaded)

        if idx_pos < total_chunks - 1 and chunk_delay > 0:
            time.sleep(chunk_delay)

    v1_client = genai.Client(
        api_key=api_key,
        http_options={"timeout": 300_000, "retry_options": {"attempts": 1}},
    )

    combined_raw_len = sum(len(item["text"]) for item in chunk_results)
    if total_chunks == 1 or combined_raw_len <= 28_000:
        _notify(cb, "refine", 56, f"ویراستاری، یکدست‌سازی گویندگان و تحلیل با {llm_model}...")
        refine_prompt = _build_refine_single_prompt(chunk_results, config)
        try:
            final_text, used_llm = _run_with_model_fallback(
                primary_model=llm_model,
                fallback_order=llm_order,
                auto_fallback=auto_fallback,
                run_for_model=lambda m, temp: _call_with_retry(
                    lambda: _stream_interaction(
                        client=v1_client,
                        model=m,
                        input_payload=refine_prompt,
                        cb=cb,
                        stage="refine",
                        start_pct=56,
                        end_pct=97,
                        expected_chars=max(1200, combined_raw_len + 1500),
                        status_prefix=f"در حال اصلاح و نگارش یادداشت با {m}",
                        temperature=temp,
                    ),
                    cb,
                    "refine",
                    56,
                    max_attempts=2 if (auto_fallback and len(llm_order) > 1 and m != llm_order[-1]) else 4,
                ),
                cb=cb,
                stage="refine",
                percent=56,
            )
        except Exception as exc:
            return _raw_transcribe_fallback(chunk_results, active_transcribe_model, exc)
        if not final_text:
            raise RuntimeError("مرحله اصلاح و خلاصه‌سازی خروجی متنی برنگرداند.")
        if tpl["skip_synthesis"] and "## متن کامل و ویرایش‌شده گفتگو" not in final_text:
            final_text = "## متن کامل و ویرایش‌شده گفتگو (با تفکیک گویندگان)\n\n" + final_text
        return final_text, f"{active_transcribe_model} + {used_llm}"

    # Multi-chunk cascaded refinement: conserve top-model RPD on chunk cleanup, use top model on final synthesis
    chunk_cleanup_model = (
        next((m for m in llm_order if m != "gemini-4-hydrogen"), llm_model)
        if llm_model == "gemini-4-hydrogen"
        else llm_model
    )
    cleanup_order = [m for m in llm_order if m != "gemini-4-hydrogen"] + (
        ["gemini-4-hydrogen"] if "gemini-4-hydrogen" in llm_order else []
    )
    reconciled_parts: list[str] = []
    continuity_summary = ""
    used_llm_models: list[str] = []
    ref_span = 27.0 / total_chunks  # 55 -> 82

    try:
        for idx_pos, item in enumerate(chunk_results):
            c_idx = item["index"]
            r_start = int(55 + idx_pos * ref_span)
            r_end = int(55 + (idx_pos + 1) * ref_span)
            c_prompt = _build_refine_chunk_prompt(
                chunk_item=item,
                total_chunks=total_chunks,
                config=config,
                continuity_summary=continuity_summary,
                overlap_seconds=overlap_seconds,
            )
            raw_refined, chunk_cleanup_model = _run_with_model_fallback(
                primary_model=chunk_cleanup_model,
                fallback_order=cleanup_order,
                auto_fallback=auto_fallback,
                run_for_model=lambda m, temp, p=c_prompt, t=item["text"]: _call_with_retry(
                    lambda: _stream_interaction(
                        client=v1_client,
                        model=m,
                        input_payload=p,
                        cb=cb,
                        stage="refine",
                        start_pct=r_start,
                        end_pct=r_end,
                        expected_chars=max(500, len(t)),
                        status_prefix=f"یکدست‌سازی گویندگان قطعه {c_idx} از {total_chunks} ({m})",
                        chunk_index=c_idx,
                        chunk_total=total_chunks,
                        temperature=temp,
                    ),
                    cb,
                    "refine",
                    r_start,
                    chunk_index=c_idx,
                    chunk_total=total_chunks,
                    max_attempts=2 if (auto_fallback and len(cleanup_order) > 1 and m != cleanup_order[-1]) else 4,
                ),
                cb=cb,
                stage="refine",
                percent=r_start,
                chunk_index=c_idx,
                chunk_total=total_chunks,
            )
            if chunk_cleanup_model not in used_llm_models:
                used_llm_models.append(chunk_cleanup_model)
            clean_part, continuity_summary = _strip_continuity(raw_refined)
            if clean_part:
                reconciled_parts.append(
                    f"### بخش {c_idx} ({format_duration(item['start'])} تا {format_duration(item['end'])})\n\n{clean_part}"
                )
    except Exception as exc:
        return _raw_transcribe_fallback(chunk_results, active_transcribe_model, exc)

    full_transcript = "\n\n".join(reconciled_parts).strip()
    if tpl["skip_synthesis"]:
        return (
            "## متن کامل و ویرایش‌شده گفتگو (با تفکیک گویندگان)\n\n" + full_transcript,
            f"{active_transcribe_model} + {' / '.join(used_llm_models) or chunk_cleanup_model}",
        )

    _notify(cb, "synthesize", 83, f"جمع‌بندی نهایی با قالب «{tpl['label']}» ({llm_model})...")
    try:
        analysis_md, synth_model = _run_with_model_fallback(
            primary_model=llm_model,
            fallback_order=llm_order,
            auto_fallback=auto_fallback,
            run_for_model=lambda m, temp: _call_with_retry(
                lambda: _stream_interaction(
                    client=v1_client,
                    model=m,
                    input_payload=_build_synthesis_prompt(full_transcript, config),
                    cb=cb,
                    stage="synthesize",
                    start_pct=83,
                    end_pct=97,
                    expected_chars=2400,
                    status_prefix=f"تدوین خلاصه نهایی ({m})",
                    temperature=temp,
                ),
                cb,
                "synthesize",
                83,
                max_attempts=2 if (auto_fallback and len(llm_order) > 1 and m != llm_order[-1]) else 4,
            ),
            cb=cb,
            stage="synthesize",
            percent=83,
        )
    except Exception as exc:
        get_logger().error("مرحله جمع‌بندی نهایی ناموفق بود؛ ذخیره متن کامل بازبینی‌شده: %s", exc)
        return (
            f"{_RAW_FALLBACK_BANNER}\n\n"
            "## متن کامل و ویرایش‌شده گفتگو (با تفکیک گویندگان)\n\n"
            f"{full_transcript}",
            f"{active_transcribe_model} + {' / '.join(used_llm_models) or chunk_cleanup_model} (بدون خلاصه‌سازی)",
        )
    if synth_model not in used_llm_models:
        used_llm_models.append(synth_model)
    final_md = (
        f"{analysis_md}\n\n"
        "## متن کامل و ویرایش‌شده گفتگو (با تفکیک گویندگان)\n\n"
        f"{full_transcript}"
    )
    return final_md, f"{active_transcribe_model} + {' / '.join(used_llm_models)}"


def process_audio_file(
    file_path: Path,
    config_override: dict[str, Any] | None = None,
    progress_cb: ProgressCallback | None = None,
    title_override: str | None = None,
    note_heading_prefix: str = "یادداشت جلسه",
    mode_label_override: str | None = None,
    record_processed_state: bool = True,
) -> dict[str, Any]:
    """Process an audio/video file end-to-end and write a Markdown note to output_notes/."""
    logger = get_logger()
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"فایل صوتی یافت نشد: {file_path}")

    config = load_config()
    if config_override:
        config.update({k: v for k, v in config_override.items() if v is not None})

    tpl = get_template(config.get("template"))
    api_key = get_api_key()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    job_temp_dir = TEMP_DIR / f"job_{uuid.uuid4().hex[:10]}"
    job_temp_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()

    try:
        logger.info(
            "شروع پردازش فایل: %s (حالت: %s | قالب: %s)",
            file_path.name,
            config.get("mode", "transcribe_then_refine"),
            tpl["key"],
        )
        _notify(progress_cb, "prepare", 5, f"بررسی و آماده‌سازی فایل {file_path.name}...")
        prepared_path, mime_type, duration = prepare_audio_for_api(file_path, job_temp_dir)
        _notify(progress_cb, "prepare", 10, f"فایل آماده شد (مدت: {format_duration(duration)}).")

        mode = str(config.get("mode") or "transcribe_then_refine")
        if mode == "unified":
            body_md, used_model = _run_unified_mode(
                api_key=api_key,
                prepared_path=prepared_path,
                mime_type=mime_type,
                duration=duration,
                job_temp_dir=job_temp_dir,
                config=config,
                cb=progress_cb,
            )
            mode_label = "یکپارچه مستقیم"
        else:
            mode = "transcribe_then_refine"
            body_md, used_model = _run_transcribe_then_refine_mode(
                api_key=api_key,
                prepared_path=prepared_path,
                mime_type=mime_type,
                duration=duration,
                job_temp_dir=job_temp_dir,
                config=config,
                cb=progress_cb,
            )
            mode_label = "ترکیبی هوشمند (Transcribe + مدل برتر)"

        _notify(progress_cb, "save", 98, "در حال ذخیره فایل خروجی Markdown...")
        now = datetime.now()
        timestamp = now.strftime("%Y%m%d-%H%M%S")
        display_title = (title_override or "").strip() or file_path.stem
        safe_stem = "".join(ch if ch not in '<>:"/\\|?*' else "_" for ch in display_title).strip() or "meeting"
        out_path = OUTPUT_DIR / f"{safe_stem}_{timestamp}.md"
        effective_mode_label = mode_label_override or mode_label

        header = (
            f"# {note_heading_prefix}: {display_title}\n\n"
            f"- **فایل منبع:** `{file_path.name}`\n"
            f"- **تاریخ پردازش:** {now.strftime('%Y-%m-%d %H:%M:%S')}\n"
            f"- **مدت‌زمان:** {format_duration(duration)}\n"
            f"- **حالت پردازش:** {effective_mode_label}\n"
            f"- **قالب خروجی:** {tpl['label']}\n"
            f"- **مدل استفاده‌شده:** `{used_model}`\n"
            f"- **زبان:** `{config.get('language_code', 'fa-IR')}`\n\n"
            "---\n\n"
        )
        full_markdown = header + body_md.strip() + "\n"
        out_path.write_text(full_markdown, encoding="utf-8")

        if record_processed_state:
            mark_processed(file_path, out_path, mode=mode, model=used_model)
        total_sec = time.monotonic() - started
        logger.info("پایان موفق پردازش %s -> %s (در %.1f ثانیه)", file_path.name, out_path.name, total_sec)
        _notify(progress_cb, "done", 100, f"تکمیل شد ({format_duration(duration)} | {used_model})")

        return {
            "output_path": str(out_path),
            "output_filename": out_path.name,
            "input_filename": file_path.name,
            "duration_sec": duration,
            "duration_formatted": format_duration(duration),
            "mode": mode,
            "template": tpl["key"],
            "model": used_model,
            "markdown": full_markdown,
        }
    finally:
        shutil.rmtree(job_temp_dir, ignore_errors=True)


def synthesize_live_transcript(
    transcript_text: str,
    config_override: dict[str, Any] | None = None,
    session_title: str = "",
    duration_sec: float = 0.0,
    live_model: str = "gemini-3.5-transcribe-live",
) -> dict[str, Any]:
    """Generate a templated Markdown note in output_notes/ from a live transcript."""
    logger = get_logger()
    cleaned_transcript = _dedupe_repetitions((transcript_text or "").strip())
    if not cleaned_transcript:
        raise ValueError("متنی برای ساخت یادداشت زنده وجود ندارد.")

    config = load_config()
    if config_override:
        config.update({k: v for k, v in config_override.items() if v is not None})

    tpl = get_template(config.get("template"))
    llm_order, _ = _get_non_lite_orders()
    llm_model = str(config.get("llm_model") or llm_order[0])
    if "lite" in llm_model.lower():
        llm_model = llm_order[0]
    auto_fallback = bool(config.get("auto_fallback", True))

    used_model = live_model
    if tpl["skip_synthesis"]:
        body_md = "## متن کامل و پیاده‌سازی‌شده جلسه زنده\n\n" + cleaned_transcript
    else:
        api_key = get_api_key()
        client = genai.Client(
            api_key=api_key,
            http_options={"timeout": 300_000, "retry_options": {"attempts": 1}},
        )
        logger.info("شروع خلاصه‌سازی جلسه زنده با قالب %s (%s)...", tpl["key"], llm_model)
        synth_prompt = _build_synthesis_prompt(cleaned_transcript, config)
        try:
            analysis_md, used_llm = _run_with_model_fallback(
                primary_model=llm_model,
                fallback_order=llm_order,
                auto_fallback=auto_fallback,
                run_for_model=lambda m, temp: _call_with_retry(
                    lambda: _stream_interaction(
                        client=client,
                        model=m,
                        input_payload=synth_prompt,
                        cb=None,
                        stage="live_synthesize",
                        start_pct=10,
                        end_pct=95,
                        expected_chars=2400,
                        status_prefix=f"خلاصه‌سازی جلسه زنده ({m})",
                        temperature=temp,
                    ),
                    None,
                    "live_synthesize",
                    10,
                    max_attempts=2 if (auto_fallback and len(llm_order) > 1 and m != llm_order[-1]) else 4,
                ),
                cb=None,
                stage="live_synthesize",
                percent=10,
            )
            used_model = f"{live_model} + {used_llm}"
            body_md = (
                f"{analysis_md}\n\n"
                "## متن کامل جلسه زنده\n\n"
                f"{cleaned_transcript}"
            )
        except Exception as exc:
            logger.warning("خلاصه‌سازی جلسه زنده ناموفق بود؛ ذخیره متن خام کامل (%s)", exc)
            used_model = f"{live_model} (بدون خلاصه‌سازی)"
            body_md = (
                f"{_RAW_FALLBACK_BANNER}\n\n"
                "## متن کامل جلسه زنده\n\n"
                f"{cleaned_transcript}"
            )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    now = datetime.now()
    timestamp = now.strftime("%Y%m%d-%H%M%S")
    raw_title = (session_title or "").strip() or "جلسه_زنده"
    safe_stem = "".join(ch if ch not in '<>:"/\\|?*' else "_" for ch in raw_title).strip() or "live_meeting"
    out_path = OUTPUT_DIR / f"{safe_stem}_{timestamp}.md"

    header = (
        f"# یادداشت جلسه زنده: {raw_title}\n\n"
        f"- **تاریخ ثبت:** {now.strftime('%Y-%m-%d %H:%M:%S')}\n"
        f"- **مدت‌زمان ضبط زنده:** {format_duration(duration_sec)}\n"
        "- **حالت پردازش:** تبدیل زنده (Live API)\n"
        f"- **قالب خروجی:** {tpl['label']}\n"
        f"- **مدل استفاده‌شده:** `{used_model}`\n"
        f"- **زبان:** `{config.get('language_code', 'fa-IR')}`\n\n"
        "---\n\n"
    )
    full_markdown = header + body_md.strip() + "\n"
    out_path.write_text(full_markdown, encoding="utf-8")
    logger.info("خروجی جلسه زنده ذخیره شد: %s", out_path.name)

    return {
        "output_path": str(out_path),
        "output_filename": out_path.name,
        "model": used_model,
        "markdown": full_markdown,
    }


def split_note_header_and_body(markdown: str) -> tuple[str, str]:
    """Split a generated note into (metadata header incl. --- separator, body Markdown)."""
    normalized = re.sub(r"\r\n?", "\n", markdown or "")
    stripped = normalized.lstrip()
    if stripped.startswith("# یادداشت"):
        sep_idx = stripped.find("\n---\n", 0, 1500)
        if sep_idx != -1:
            split_end = sep_idx + len("\n---\n")
            header = stripped[:split_end].rstrip("\n") + "\n\n"
            body = stripped[split_end:].lstrip("\n")
            return header, body
    return "", normalized


def _extract_tag(text: str, tag: str) -> str:
    match = re.search(rf"<{re.escape(tag)}>(.*?)</{re.escape(tag)}>", text or "", re.DOTALL | re.IGNORECASE)
    return match.group(1).strip() if match else ""


def _parse_bullet_lines(raw: str, limit: int | None = None) -> list[str]:
    items: list[str] = []
    for line in (raw or "").splitlines():
        cleaned = re.sub(r"^(?:[-*•–]+|\d+[.)])\s*", "", line.strip()).strip()
        if not cleaned or cleaned in {"-", "—", "ندارد", "هیچ"}:
            continue
        items.append(cleaned)
        if limit is not None and len(items) >= limit:
            break
    return items


def _format_chat_turns(messages: list[dict[str, str]], max_turns: int = 12) -> str:
    lines: list[str] = []
    for msg in (messages or [])[-max_turns:]:
        role = str(msg.get("role") or "user").lower()
        content = str(msg.get("content") or "").strip()
        if not content:
            continue
        label = "کاربر" if role == "user" else "دستیار"
        lines.append(f"**{label}:** {content}")
    return "\n\n".join(lines)


def chat_with_note(
    note_markdown: str,
    messages: list[dict[str, str]],
    mode: str = "auto",
    config_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Answer questions about a meeting note or produce a structured, confirmable revision proposal."""
    logger = get_logger()
    config = load_config()
    if config_override:
        config.update({k: v for k, v in config_override.items() if v is not None})

    llm_order, _ = _get_non_lite_orders()
    llm_model = str(config.get("llm_model") or llm_order[0])
    if "lite" in llm_model.lower():
        llm_model = llm_order[0]
    auto_fallback = bool(config.get("auto_fallback", True))

    safe_mode = mode if mode in {"auto", "ask", "edit", "find_uncertainties"} else "auto"
    header, body = split_note_header_and_body(note_markdown)
    turns_text = _format_chat_turns(messages, max_turns=12)

    if safe_mode == "find_uncertainties":
        mode_instructions = (
            "حالت فعلی: **یافتن موارد مشکوک و نامطمئن**.\n"
            "- یادداشت را با دقت بررسی کن و ۳ تا ۶ مورد مهم و نامطمئن (کلمات عجیب یا احتمالاً غلط آوایی ASR، "
            "نام واقعی گویندگان مثل «گوینده ۱ / گوینده ۲»، یا واحد/عدد مبهم) را به‌صورت فهرست شماره‌دار، کوتاه و شفاف داخل `<REPLY>...</REPLY>` بنویس.\n"
            "- در پایان یادآوری کن که کاربر می‌تواند در یک پیام کوتاه پاسخ این موارد را بدهد تا نسخه اصلاح‌شده آماده شود.\n"
            "- در این حالت به هیچ وجه تگ `<UPDATED_BODY>` یا `<CHANGES>` تولید نکن."
        )
    elif safe_mode == "ask":
        mode_instructions = (
            "حالت فعلی: **پرسش‌وپاسخ و تولید خروجی جانبی (بدون تغییر یادداشت)**.\n"
            "- فقط به سوال کاربر پاسخ بده یا خروجی جانبی خواسته‌شده (مثلاً پیام آماده تلگرام، ایمیل، لیست تسک) را داخل `<REPLY>...</REPLY>` بنویس.\n"
            "- به هیچ وجه تگ `<UPDATED_BODY>` تولید نکن."
        )
    elif safe_mode == "edit":
        mode_instructions = (
            "حالت فعلی: **اصلاح و ویرایش یادداشت**.\n"
            "- اصلاحات درخواستی کاربر (مثل تصحیح کلمات اشتباه، جایگزینی نام واقعی گویندگان، تکمیل واحد اعداد، بازنویسی یا کوتاه‌کردن خلاصه) "
            "را به‌صورت کامل و هماهنگ در تمام بخش‌های مربوطه (خلاصه مدیریتی، تصمیم‌ها، جدول اقدامات، نکات کلیدی، سوالات باز و متن کامل گفتگو) اعمال کن.\n"
            "- پاسخ کوتاه و دوستانه به کاربر را داخل `<REPLY>...</REPLY>` بگذار.\n"
            "- فهرست ۱ تا ۵ خطی تغییرات کلیدی را (هر خط یک مورد) داخل `<CHANGES>...</CHANGES>` بگذار.\n"
            "- اگر اسم خاص یا اصطلاح تخصصی جدیدی اصلاح شد که ذخیره آن در واژه‌نامه جلسات بعدی مفید است، تا ۵ مورد را (هر خط یک اصطلاح) داخل `<VOCAB>...</VOCAB>` بنویس.\n"
            "- متن **کامل** بدنه به‌روزشده Markdown (بدون تکرار هدر فراداده `# یادداشت...` بالای `---`) را داخل `<UPDATED_BODY>...</UPDATED_BODY>` قرار بده و هیچ بخش غیرمرتبط یا نوبت صحبتی را حذف نکن."
        )
    else:
        mode_instructions = (
            "حالت فعلی: **تشخیص هوشمند (`auto`)**.\n"
            "- اگر کاربر صرفاً سوال می‌پرسد یا خروجی جانبی می‌خواهد (مثل پیام تلگرام، ایمیل، استخراج یک لیست بدون تغییر فایل)، فقط داخل `<REPLY>...</REPLY>` پاسخ بده و `<UPDATED_BODY>` تولید نکن.\n"
            "- اما اگر کاربر درخواست اصلاح کلمه، جایگزینی نام گویندگان، تکمیل عدد/واحد، بازنویسی، کوتاه‌کردن خلاصه یا ویرایش یادداشت دارد:\n"
            "  1) توضیح کوتاه تغییرات را داخل `<REPLY>...</REPLY>` بنویس.\n"
            "  2) فهرست ۱ تا ۵ خطی تغییرات را (هر خط یک مورد) داخل `<CHANGES>...</CHANGES>` بگذار.\n"
            "  3) در صورت وجود اصطلاح تخصصی یا نام خاص جدید، تا ۵ مورد را داخل `<VOCAB>...</VOCAB>` بنویس.\n"
            "  4) متن **کامل** بدنه به‌روزشده Markdown (بدون هدر فراداده `# یادداشت...` بالای `---`) را داخل `<UPDATED_BODY>...</UPDATED_BODY>` قرار بده."
        )

    header_ctx = f"**فراداده یادداشت (فقط برای آگاهی — در `<UPDATED_BODY>` تکرار نکن):**\n{header.strip()}\n\n" if header else ""
    prompt = (
        "شما دستیار هوشمند فارسی برای بررسی، پرسش‌وپاسخ و اصلاح دقیق یادداشت‌های جلسات هستید.\n"
        "فقط از اطلاعات موجود در یادداشت و توضیحات خود کاربر استفاده کن و هیچ واقعیت یا تصمیم جدیدی اختراع نکن.\n\n"
        f"{mode_instructions}\n\n"
        f"{header_ctx}"
        f"**متن فعلی بدنه یادداشت:**\n\n{body.strip()}\n\n"
        f"**تاریخچه گفتگو:**\n\n{turns_text or 'کاربر: موارد مشکوک این یادداشت را پیدا کن.'}\n\n"
        "پاسخ خود را دقیقاً با تگ‌های خواسته‌شده ارائه بده."
    )

    api_key = get_api_key()
    client = genai.Client(
        api_key=api_key,
        http_options={"timeout": 300_000, "retry_options": {"attempts": 1}},
    )
    logger.info("شروع چت یادداشت (حالت: %s | مدل: %s)...", safe_mode, llm_model)
    raw_text, used_llm = _run_with_model_fallback(
        primary_model=llm_model,
        fallback_order=llm_order,
        auto_fallback=auto_fallback,
        run_for_model=lambda m, temp: _call_with_retry(
            lambda: _stream_interaction(
                client=client,
                model=m,
                input_payload=prompt,
                cb=None,
                stage="note_chat",
                start_pct=10,
                end_pct=95,
                expected_chars=max(600, len(body) if safe_mode in {"edit", "auto"} else 800),
                status_prefix=f"پاسخ دستیار ({m})",
                temperature=temp,
            ),
            None,
            "note_chat",
            10,
            max_attempts=2 if (auto_fallback and len(llm_order) > 1 and m != llm_order[-1]) else 4,
        ),
        cb=None,
        stage="note_chat",
        percent=10,
    )

    reply = _extract_tag(raw_text, "REPLY")
    changes_raw = _extract_tag(raw_text, "CHANGES")
    vocab_raw = _extract_tag(raw_text, "VOCAB")
    updated_body = _extract_tag(raw_text, "UPDATED_BODY") if safe_mode in {"edit", "auto"} else ""

    if not reply:
        fallback = re.sub(
            r"<(UPDATED_BODY|CHANGES|VOCAB)>.*?</\1>",
            "",
            raw_text or "",
            flags=re.DOTALL | re.IGNORECASE,
        )
        fallback = re.sub(r"</?REPLY>", "", fallback, flags=re.IGNORECASE).strip()
        reply = fallback or "پاسخی از مدل دریافت نشد."

    changes = _parse_bullet_lines(changes_raw, limit=8)
    suggested_vocab = _parse_bullet_lines(vocab_raw, limit=5)

    proposed_markdown = ""
    if updated_body:
        if updated_body.lstrip().startswith("# یادداشت"):
            _, stripped_body = split_note_header_and_body(updated_body)
            updated_body = stripped_body or updated_body
        updated_body = updated_body.strip()
        if updated_body:
            proposed_markdown = (header + updated_body + "\n") if header else (updated_body + "\n")

    return {
        "reply": reply,
        "has_proposal": bool(proposed_markdown),
        "proposed_markdown": proposed_markdown,
        "changes": changes,
        "suggested_vocab": suggested_vocab,
        "model": used_llm,
    }


def direct_agent_chat(
    messages: list[dict[str, str]],
    attached_notes: list[dict[str, str]] | None = None,
    custom_files: list[dict[str, Any]] | None = None,
    missing_notes: list[str] | None = None,
    config_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Specialized Persian STT, meeting analysis, and knowledge-management assistant chat."""
    logger = get_logger()
    config = load_config()
    raw_req_model = str((config_override or {}).get("llm_model") or "").strip()
    is_auto_mode = raw_req_model.lower() == "auto"
    if config_override:
        filtered = {
            k: v
            for k, v in config_override.items()
            if v is not None and not (k == "llm_model" and str(v).strip().lower() == "auto")
        }
        config.update(filtered)

    llm_order, _ = _get_non_lite_orders()
    llm_model = str(config.get("llm_model") or llm_order[0])
    if is_auto_mode or "lite" in llm_model.lower():
        llm_model = str(config.get("llm_model") or llm_order[0]) if not "lite" in str(config.get("llm_model") or "").lower() else llm_order[0]
    auto_fallback = True if is_auto_mode else bool(config.get("auto_fallback", True))

    notes_block = ""
    attached_list = list(attached_notes or [])[:12]
    if attached_list:
        parts: list[str] = []
        for idx, item in enumerate(attached_list, start=1):
            fname = str(item.get("filename") or f"note_{idx}.md")
            content = str(item.get("content") or "").strip()[:25_000]
            parts.append(f"### یادداشت {idx}: `{fname}`\n\n{content}")
        notes_block = (
            "\n\n**یادداشت‌های پیوست‌شده به عنوان منبع (در صورت استناد، نام فایل را ذکر کن):**\n\n"
            + "\n\n---\n\n".join(parts)
        )

    custom_list = list(custom_files or [])[:5]
    text_file_parts: list[str] = []
    pdf_files: list[dict[str, str]] = []
    for idx, item in enumerate(custom_list, start=1):
        fname = str(item.get("filename") or f"file_{idx}")
        kind = str(item.get("kind") or "text")
        if kind == "pdf":
            pdf_path = str(item.get("path") or "")
            if pdf_path and Path(pdf_path).is_file():
                pdf_files.append({"filename": fname, "path": pdf_path})
        else:
            content = str(item.get("content") or "").strip()[:35_000]
            if content:
                text_file_parts.append(f"### فایل پیوست {idx}: `{fname}`\n\n{content}")

    custom_block = ""
    if text_file_parts:
        custom_block += (
            "\n\n**فایل‌های متنی/Word پیوست‌شده توسط کاربر (در صورت استناد، نام فایل را ذکر کن):**\n\n"
            + "\n\n---\n\n".join(text_file_parts)
        )
    if pdf_files:
        pdf_names = "، ".join(f"`{p['filename']}`" for p in pdf_files)
        custom_block += (
            f"\n\n**فایل‌های PDF پیوست‌شده همراه این پیام:** {pdf_names} "
            "(محتوای این PDFها مستقیماً به پیام پیوست شده است؛ در صورت استناد، نام فایل را ذکر کن.)"
        )

    missing_block = ""
    cleaned_missing = [str(m).strip() for m in (missing_notes or []) if str(m).strip()]
    if cleaned_missing:
        missing_names = "، ".join(f"`{m}`" for m in cleaned_missing)
        missing_block = (
            f"\n\n**توجه مهم:** یادداشت‌های قبلی زیر از پوشه `output_notes` حذف شده‌اند و در دسترس نیستند: {missing_names}. "
            "به هیچ وجه محتوای آن‌ها را حدس نزن یا جعل نکن."
        )

    has_any_source = bool(attached_list or text_file_parts or pdf_files)
    turns_text = _format_chat_turns(messages, max_turns=16)

    system_line = (
        "تو **«دستیار هوشمند تبدیل صوت به متن، تحلیل جلسات و مدیریت دانش»** داخل این برنامه لوکال هستی.\n"
        "حوزه تخصصی تو دقیقاً موارد زیر است:\n"
        "1. تحلیل، جمع‌بندی و مقایسه یادداشت‌های جلسات و فایل‌های صوتی پیاده‌سازی‌شده (`output_notes`).\n"
        "2. استخراج تصمیم‌ها، نکات کلیدی، سوالات باز و جدول اقدامات (Action Items) با مسئول و زمان‌بندی.\n"
        "3. تبدیل محتوای جلسات یا فایل‌های پیوست‌شده به ایمیل پیگیری، پیام آماده تلگرام، صورت‌جلسه مدیریتی، یا سند دانش ساختاریافته.\n"
        "4. بازنویسی، ویراستاری و شفاف‌سازی متن‌های پیاده‌سازی‌شده فارسی (و کمک به رفع ابهام کلمات ASR).\n"
        "5. بررسی و تحلیل فایل‌های پیوست‌شده کاربر (یادداشت‌های `.md` و فایل‌های `.txt`, `.docx`, `.pdf`, `.srt`, `.csv`, ...).\n"
        "6. راهنمایی دقیق درباره قابلیت‌های همین برنامه: «تبدیل فایل صوتی» با تقویت هوشمند صدا و برش روی سکوت، "
        "«جلسه زنده دوگذری (Two-Pass)» با میکروفون و صدای سیستم (WASAPI Loopback)، «پوشه هوشمند `input_audio`»، "
        "پنل «چت و اصلاح یادداشت» با پیش‌نمایش تغییرات و بازگردانی (Undo)، و «واژه‌نامه اختصاصی».\n\n"
        "قوانین رفتار:\n"
        "- اگر کاربر سلام کرد یا پرسید «چه کارهایی می‌توانی بکنی؟» یا درخواست معرفی داد، فقط در نقش تخصصی بالا خودت را معرفی کن و به هیچ وجه قابلیت‌های عمومی و نامرتبط مثل برنامه‌ریزی سفر، حل مسائل ریاضی عمومی، آموزش گرامر زبان یا برنامه‌نویسی عمومی را فهرست نکن.\n"
        "- پاسخ‌ها را صمیمی، حرفه‌ای، دقیق و با قالب Markdown تمیز فارسی بنویس.\n"
    )
    if has_any_source:
        system_line += (
            "- کاربر یک یا چند منبع (یادداشت جلسه یا فایل پیوست) انتخاب کرده است. پاسخ‌ها را دقیقاً مستند به همین منابع و با ذکر نام فایل هنگام استناد بنویس. "
            "اگر نکته‌ای در منابع پیوست‌شده نیامده بود، شفاف بگو که در این منابع وجود ندارد."
        )
    else:
        system_line += (
            "- در حال حاضر هیچ یادداشت یا فایلی به این گفتگو پیوست نشده است. "
            "اگر کاربر درباره خلاصه، مقایسه، تسک‌ها یا ایمیل مربوط به جلساتش پرسید، مودبانه راهنمایی کن که از بخش «پیوست منابع (یادداشت‌ها و فایل‌های شما)» در بالای صفحه، یادداشت‌های مورد نظر را انتخاب یا فایل خود را آپلود کند."
        )

    prompt = (
        f"{system_line}{notes_block}{custom_block}{missing_block}\n\n"
        f"**تاریخچه گفتگو:**\n\n{turns_text}\n\n**پاسخ دستیار:**"
    )

    api_key = get_api_key()
    client = genai.Client(
        api_key=api_key,
        http_options={"timeout": 300_000, "retry_options": {"attempts": 1}},
    )
    uploaded_docs: list[Any] = []
    doc_parts: list[dict[str, Any]] = []
    try:
        for pdf in pdf_files:
            pdf_path = Path(pdf["path"])
            size_bytes = pdf_path.stat().st_size
            if size_bytes <= 4 * 1024 * 1024:
                b64 = base64.b64encode(pdf_path.read_bytes()).decode("ascii")
                doc_parts.append(
                    {
                        "type": "document",
                        "data": b64,
                        "mime_type": "application/pdf",
                    }
                )
            else:
                uploaded = _call_with_retry(
                    lambda p=pdf_path: _upload_and_wait(client, p, "application/pdf"),
                    None,
                    "direct_chat",
                    10,
                )
                uploaded_docs.append(uploaded)
                doc_parts.append(
                    {
                        "type": "document",
                        "uri": uploaded.uri,
                        "mime_type": "application/pdf",
                    }
                )

        input_payload: Any = [{"type": "text", "text": prompt}, *doc_parts] if doc_parts else prompt
        logger.info(
            "شروع چت مستقیم دستیار (مدل: %s | خودکار: %s | یادداشت: %d | فایل: %d)...",
            llm_model,
            is_auto_mode,
            len(attached_list),
            len(text_file_parts) + len(pdf_files),
        )
        reply_text, used_llm = _run_with_model_fallback(
            primary_model=llm_model,
            fallback_order=llm_order,
            auto_fallback=auto_fallback,
            run_for_model=lambda m, temp: _call_with_retry(
                lambda: _stream_interaction(
                    client=client,
                    model=m,
                    input_payload=input_payload,
                    cb=None,
                    stage="direct_chat",
                    start_pct=10,
                    end_pct=95,
                    expected_chars=1200,
                    status_prefix=f"پاسخ دستیار ({m})",
                    temperature=temp,
                ),
                None,
                "direct_chat",
                10,
                max_attempts=2 if (auto_fallback and len(llm_order) > 1 and m != llm_order[-1]) else 4,
            ),
            cb=None,
            stage="direct_chat",
            percent=10,
        )
        return {
            "reply": reply_text.strip(),
            "model": used_llm,
        }
    finally:
        for uploaded in uploaded_docs:
            _safe_delete_file(client, uploaded)
