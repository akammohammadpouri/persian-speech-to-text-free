"""FastAPI backend for the Persian Meeting Transcription & Notes local web UI."""

from __future__ import annotations

import asyncio
import re
import shutil
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel

from src.chat_store import (
    ALLOWED_CHAT_FILE_EXTENSIONS,
    MAX_CUSTOM_FILE_BYTES,
    add_custom_file,
    append_exchange,
    create_chat,
    delete_chat,
    get_chat,
    get_chat_custom_files_for_llm,
    list_chats,
    remove_custom_file,
    update_chat,
)
from src.gemini_pipeline import chat_with_note, direct_agent_chat, split_note_header_and_body
from src.live_audio import list_audio_devices
from src.live_transcriber import LiveTranscriptionManager
from src.logging_setup import clear_log_buffer, get_logger, get_recent_logs, setup_logging
from src.model_registry import get_available_models
from src.settings import (
    INPUT_DIR,
    LOG_DIR,
    OUTPUT_DIR,
    SUPPORTED_EXTENSIONS,
    ensure_directories,
    has_api_key,
    load_config,
    normalize_vocabulary,
    save_config,
)
from src.templates import list_templates
from src.watcher import SmartFolderWatcher, compute_eta_seconds, scan_unprocessed_files

setup_logging()

STATIC_DIR = Path(__file__).resolve().parent / "static"

_jobs_lock = threading.Lock()
_jobs_by_id: dict[str, dict[str, Any]] = {}
_job_order: deque[str] = deque(maxlen=50)
_note_undo_lock = threading.Lock()
_note_undo_history: dict[str, list[str]] = {}
MAX_UNDO_SNAPSHOTS = 5


def _record_job_update(job: dict[str, Any]) -> None:
    jid = job["id"]
    with _jobs_lock:
        if jid not in _jobs_by_id:
            _job_order.appendleft(jid)
        _jobs_by_id[jid] = dict(job)


watcher = SmartFolderWatcher(on_job_update=_record_job_update, scan_existing_on_start=False)
live_manager = LiveTranscriptionManager()


@asynccontextmanager
async def lifespan(_app: FastAPI):
    setup_logging()
    ensure_directories()
    cfg = load_config()
    watcher.set_max_concurrency(int(cfg.get("max_concurrent_jobs", 1)))
    if cfg.get("auto_watch_on_web_start", True):
        watcher.start()
    else:
        watcher.ensure_worker_only()
    get_logger().info("سرور رابط وب روی پورت %s آماده است.", cfg.get("port", 8765))
    try:
        yield
    finally:
        live_manager.stop(generate_note=False)
        watcher.stop()


app = FastAPI(title="دستیار صوتی جلسات", lifespan=lifespan)


class ConfigUpdate(BaseModel):
    mode: str | None = None
    template: str | None = None
    llm_model: str | None = None
    transcribe_model: str | None = None
    language_code: str | None = None
    enable_diarization: bool | None = None
    auto_fallback: bool | None = None
    unified_chunk_minutes: int | None = None
    chunk_minutes: int | None = None
    overlap_seconds: int | None = None
    max_concurrent_jobs: int | None = None
    chunk_delay_seconds: int | None = None
    custom_vocabulary: list[str] | str | None = None
    speaker_hints: str | None = None
    meeting_context: str | None = None
    auto_watch_on_web_start: bool | None = None


def _safe_note_path(filename: str) -> Path:
    if not filename or Path(filename).name != filename or not filename.lower().endswith(".md"):
        raise HTTPException(status_code=400, detail="نام فایل نامعتبر است.")
    candidate = (OUTPUT_DIR / filename).resolve()
    output_root = OUTPUT_DIR.resolve()
    if candidate.parent != output_root:
        raise HTTPException(status_code=400, detail="مسیر غیرمجاز است.")
    if not candidate.exists() or not candidate.is_file():
        raise HTTPException(status_code=404, detail="فایل خروجی پیدا نشد.")
    return candidate


def _resolve_existing_note_path_optional(filename: str) -> Path | None:
    if not filename or Path(filename).name != filename or not filename.lower().endswith(".md"):
        raise HTTPException(status_code=400, detail="نام فایل نامعتبر است.")
    candidate = (OUTPUT_DIR / filename).resolve()
    output_root = OUTPUT_DIR.resolve()
    if candidate.parent != output_root:
        raise HTTPException(status_code=400, detail="مسیر غیرمجاز است.")
    if not candidate.exists() or not candidate.is_file():
        return None
    return candidate


def _sanitize_upload_filename(raw_name: str | None) -> str:
    base = Path(raw_name or "recording.mp3").name
    cleaned = "".join(ch if ch not in '<>:"/\\|?*' else "_" for ch in base).strip()
    return cleaned or "recording.mp3"


def _classify_note_source(note_path: Path) -> str:
    """Classify a Markdown note as 'live' or 'file' from its header metadata."""
    try:
        with note_path.open("rb") as f:
            head = f.read(512).decode("utf-8", errors="ignore")
    except OSError:
        return "file"
    if "# یادداشت جلسه زنده:" in head or "تبدیل زنده (Live API)" in head:
        return "live"
    return "file"


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/favicon.svg")
@app.get("/favicon.ico")
def serve_favicon() -> FileResponse:
    return FileResponse(STATIC_DIR / "favicon.svg", media_type="image/svg+xml")


_NOTE_DURATION_RE = re.compile(r"\*\*مدت‌زمان[^*]*:\*\*\s*(?:(\d+):)?(\d{1,2}):(\d{2})")


def _collect_notes_stats(note_files: list[Path]) -> tuple[int, int]:
    """Return (total_audio_seconds, recent_7d_notes) across output Markdown notes."""
    total_sec = 0
    recent_count = 0
    cutoff = time.time() - (7 * 86400)
    for p in note_files:
        try:
            if p.stat().st_mtime >= cutoff:
                recent_count += 1
            with p.open("rb") as f:
                head = f.read(700).decode("utf-8", errors="ignore")
        except OSError:
            continue
        match = _NOTE_DURATION_RE.search(head)
        if match:
            hrs = int(match.group(1) or 0)
            mins = int(match.group(2) or 0)
            secs = int(match.group(3) or 0)
            total_sec += hrs * 3600 + mins * 60 + secs
    return total_sec, recent_count


@app.get("/api/status")
def get_status() -> dict[str, Any]:
    ensure_directories()
    input_files = [
        p for p in INPUT_DIR.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    note_files = [p for p in OUTPUT_DIR.iterdir() if p.is_file() and p.suffix.lower() == ".md"]
    total_audio_seconds, recent_7d_notes = _collect_notes_stats(note_files)
    unprocessed = scan_unprocessed_files()
    models_info = get_available_models(force_refresh=False)
    return {
        "has_api_key": has_api_key(),
        "watcher_running": watcher.is_running,
        "max_concurrent_jobs": watcher.max_concurrency,
        "input_count": len(input_files),
        "unprocessed_count": len(unprocessed),
        "output_count": len(note_files),
        "total_audio_seconds": total_audio_seconds,
        "recent_7d_notes": recent_7d_notes,
        "input_dir": str(INPUT_DIR),
        "output_dir": str(OUTPUT_DIR),
        "log_file": str(LOG_DIR / "app.log"),
        "llm_models": models_info["llm_models"],
        "transcribe_models": models_info["transcribe_models"],
        "live_transcribe_models": models_info.get(
            "live_transcribe_models",
            ["gemini-3.5-transcribe-live", "gemini-transcribe-live-1"],
        ),
        "models_updated_at": models_info.get("updated_at"),
        "templates": list_templates(),
        "supported_extensions": sorted(SUPPORTED_EXTENSIONS),
    }


@app.post("/api/models/refresh")
def api_refresh_models() -> dict[str, Any]:
    return get_available_models(force_refresh=True)


@app.get("/api/config")
def api_get_config() -> dict[str, Any]:
    return load_config()


@app.post("/api/config")
def api_save_config(payload: ConfigUpdate) -> dict[str, Any]:
    updates = payload.model_dump(exclude_none=True)
    saved = save_config(updates)
    watcher.set_max_concurrency(int(saved.get("max_concurrent_jobs", 1)))
    return saved


@app.post("/api/watcher/toggle")
def api_toggle_watcher() -> dict[str, Any]:
    if watcher.is_running:
        watcher.stop_observer_only()
    else:
        watcher.start()
    return {"watcher_running": watcher.is_running}


@app.post("/api/scan")
def api_scan_folder() -> dict[str, Any]:
    watcher.ensure_worker_only()
    job_ids = watcher.scan_now()
    return {"queued_count": len(job_ids), "job_ids": job_ids}


@app.post("/api/upload")
def api_upload_audio(
    file: UploadFile = File(...),
    mode: str | None = Form(default=None),
    template: str | None = Form(default=None),
    llm_model: str | None = Form(default=None),
    transcribe_model: str | None = Form(default=None),
    enable_diarization: str | None = Form(default=None),
    auto_fallback: str | None = Form(default=None),
    custom_vocabulary: str | None = Form(default=None),
    speaker_hints: str | None = Form(default=None),
    meeting_context: str | None = Form(default=None),
) -> dict[str, Any]:
    ensure_directories()
    safe_name = _sanitize_upload_filename(file.filename)
    ext = Path(safe_name).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"فرمت {ext or 'نامشخص'} پشتیبانی نمی‌شود. فرمت‌های مجاز: {', '.join(sorted(SUPPORTED_EXTENSIONS))}",
        )

    dest_path = INPUT_DIR / safe_name
    if dest_path.exists():
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        dest_path = INPUT_DIR / f"{dest_path.stem}_{stamp}{dest_path.suffix}"

    temp_upload_path = INPUT_DIR / f".{dest_path.name}.uploading"
    try:
        with temp_upload_path.open("wb") as out_f:
            shutil.copyfileobj(file.file, out_f)
    except Exception as exc:
        temp_upload_path.unlink(missing_ok=True)
        raise HTTPException(status_code=500, detail=f"خطا در ذخیره فایل آپلودشده: {exc}") from exc
    finally:
        file.file.close()

    override: dict[str, Any] = {}
    if mode in {"unified", "transcribe_then_refine"}:
        override["mode"] = mode
    if template:
        override["template"] = template.strip()
    if llm_model:
        override["llm_model"] = llm_model.strip()
    if transcribe_model:
        override["transcribe_model"] = transcribe_model.strip()
    if enable_diarization is not None:
        override["enable_diarization"] = enable_diarization.lower() in {"true", "1", "yes", "on"}
    if auto_fallback is not None:
        override["auto_fallback"] = auto_fallback.lower() in {"true", "1", "yes", "on"}
    if custom_vocabulary is not None:
        override["custom_vocabulary"] = normalize_vocabulary(custom_vocabulary)
    if speaker_hints is not None:
        override["speaker_hints"] = speaker_hints.strip()
    if meeting_context is not None:
        override["meeting_context"] = meeting_context.strip()

    job_id = watcher.submit_uploaded_file(temp_upload_path, dest_path, config_override=override or None)
    return {"job_id": job_id, "filename": dest_path.name}


@app.get("/api/jobs")
def api_list_jobs() -> dict[str, Any]:
    now = time.time()
    result: list[dict[str, Any]] = []
    with _jobs_lock:
        for jid in _job_order:
            job = _jobs_by_id.get(jid)
            if not job:
                continue
            item = dict(job)
            if item.get("status") == "processing" and item.get("started_at"):
                elapsed = max(0.0, now - float(item["started_at"]))
                item["elapsed_sec"] = int(round(elapsed))
                item["eta_sec"] = compute_eta_seconds(elapsed, int(item.get("percent", 0)))
            result.append(item)
    return {"jobs": result[:30]}


@app.get("/api/logs")
def api_get_logs(limit: int = 120) -> dict[str, Any]:
    return {
        "logs": get_recent_logs(limit),
        "log_file": str(LOG_DIR / "app.log"),
    }


@app.post("/api/logs/clear")
def api_clear_logs() -> dict[str, bool]:
    clear_log_buffer()
    return {"cleared": True}


@app.get("/api/notes")
def api_list_notes(source: str | None = None) -> dict[str, Any]:
    ensure_directories()
    notes: list[dict[str, Any]] = []
    for p in OUTPUT_DIR.iterdir():
        if p.is_file() and p.suffix.lower() == ".md":
            note_source = _classify_note_source(p)
            if source in {"file", "live"} and note_source != source:
                continue
            stat = p.stat()
            notes.append(
                {
                    "filename": p.name,
                    "source": note_source,
                    "size_bytes": stat.st_size,
                    "modified_at": datetime.fromtimestamp(stat.st_mtime).strftime("%Y-%m-%d %H:%M:%S"),
                    "mtime": stat.st_mtime,
                }
            )
    notes.sort(key=lambda x: x["mtime"], reverse=True)
    for item in notes:
        item.pop("mtime", None)
    return {"notes": notes}


@app.get("/api/notes/{filename}")
def api_get_note(filename: str) -> dict[str, Any]:
    note_path = _safe_note_path(filename)
    with _note_undo_lock:
        can_undo = bool(_note_undo_history.get(note_path.name))
    return {
        "filename": note_path.name,
        "content": note_path.read_text(encoding="utf-8"),
        "can_undo": can_undo,
    }


@app.get("/api/notes/{filename}/download")
def api_download_note(filename: str) -> PlainTextResponse:
    note_path = _safe_note_path(filename)
    ascii_fallback = note_path.name.encode("ascii", errors="ignore").decode("ascii").strip() or "meeting_note.md"
    ascii_fallback = re.sub(r'["\\\r\n;]+', "_", ascii_fallback).strip() or "meeting_note.md"
    utf8_quoted = quote(note_path.name)
    return PlainTextResponse(
        content=note_path.read_text(encoding="utf-8"),
        media_type="text/markdown; charset=utf-8",
        headers={
            "Content-Disposition": f'attachment; filename="{ascii_fallback}"; filename*=UTF-8\'\'{utf8_quoted}'
        },
    )


class LiveStartRequest(BaseModel):
    session_title: str = ""
    source_mode: str = "both"
    mic_index: int | None = None
    loopback_index: int | None = None
    live_model: str = "gemini-3.5-transcribe-live"
    live_mode: str = "VERBATIM"
    template: str = "meeting_notes"
    llm_model: str | None = None
    language_code: str = "fa-IR"
    custom_vocabulary: list[str] | str | None = None
    speaker_hints: str | None = None
    meeting_context: str | None = None
    save_audio: bool = True
    auto_summarize: bool = True
    high_accuracy_retranscribe: bool = True


class LiveStopRequest(BaseModel):
    generate_note: bool | None = None


@app.get("/api/live/devices")
def api_live_devices() -> dict[str, Any]:
    return list_audio_devices()


@app.get("/api/live/status")
def api_live_status() -> dict[str, Any]:
    return live_manager.get_state()


@app.post("/api/live/start")
def api_live_start(payload: LiveStartRequest) -> dict[str, Any]:
    try:
        return live_manager.start(payload.model_dump())
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"خطا در شروع تبدیل زنده: {exc}") from exc


@app.post("/api/live/stop")
def api_live_stop(payload: LiveStopRequest | None = None) -> dict[str, Any]:
    gen = payload.generate_note if payload is not None else None
    return live_manager.stop(generate_note=gen)


@app.websocket("/ws/live")
async def ws_live(websocket: WebSocket) -> None:
    await websocket.accept()
    loop = asyncio.get_running_loop()
    q = live_manager.subscribe(loop)
    try:
        await websocket.send_json(live_manager.get_state())
        while True:
            try:
                snap = await asyncio.wait_for(q.get(), timeout=1.0)
            except asyncio.TimeoutError:
                snap = live_manager.get_state()
            await websocket.send_json(snap)
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        live_manager.unsubscribe(q)


class ChatMessage(BaseModel):
    role: str
    content: str


class NoteChatRequest(BaseModel):
    messages: list[ChatMessage]
    mode: str = "auto"
    llm_model: str | None = None


class NoteApplyRequest(BaseModel):
    markdown: str


class VocabAddRequest(BaseModel):
    term: str


class ChatCreateRequest(BaseModel):
    title: str | None = None
    note_filenames: list[str] = []
    model_pref: str = "auto"


class ChatUpdateRequest(BaseModel):
    title: str | None = None
    note_filenames: list[str] | None = None
    model_pref: str | None = None


class DirectChatRequest(BaseModel):
    messages: list[ChatMessage]
    note_filenames: list[str] = []
    llm_model: str | None = None
    chat_id: str | None = None
    save_to_history: bool = False


@app.post("/api/notes/{filename}/chat")
def api_note_chat(filename: str, payload: NoteChatRequest) -> dict[str, Any]:
    note_path = _safe_note_path(filename)
    mode = (payload.mode or "auto").strip()
    if mode not in {"auto", "ask", "edit", "find_uncertainties"}:
        raise HTTPException(status_code=400, detail="حالت چت نامعتبر است.")
    msgs = [{"role": m.role, "content": m.content} for m in payload.messages if (m.content or "").strip()]
    if not msgs and mode != "find_uncertainties":
        raise HTTPException(status_code=400, detail="پیامی برای ارسال وارد نشده است.")
    cfg_override = {"llm_model": payload.llm_model} if payload.llm_model else None
    try:
        note_md = note_path.read_text(encoding="utf-8")
        return chat_with_note(note_markdown=note_md, messages=msgs, mode=mode, config_override=cfg_override)
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"خطا در گفتگو با دستیار یادداشت: {exc}") from exc


@app.post("/api/notes/{filename}/apply")
def api_note_apply(filename: str, payload: NoteApplyRequest) -> dict[str, Any]:
    note_path = _safe_note_path(filename)
    incoming = (payload.markdown or "").replace("\r\n", "\n").strip()
    if not incoming:
        raise HTTPException(status_code=400, detail="محتوای پیشنهادی خالی است.")
    current_content = note_path.read_text(encoding="utf-8")
    orig_header, _ = split_note_header_and_body(current_content)
    if orig_header and not incoming.lstrip().startswith("# یادداشت"):
        final_md = orig_header + incoming + "\n"
    else:
        final_md = incoming + "\n"
    with _note_undo_lock:
        hist = _note_undo_history.setdefault(note_path.name, [])
        hist.append(current_content)
        if len(hist) > MAX_UNDO_SNAPSHOTS:
            del hist[:-MAX_UNDO_SNAPSHOTS]
    note_path.write_text(final_md, encoding="utf-8")
    return {
        "filename": note_path.name,
        "content": final_md,
        "can_undo": True,
    }


@app.post("/api/notes/{filename}/undo")
def api_note_undo(filename: str) -> dict[str, Any]:
    note_path = _safe_note_path(filename)
    with _note_undo_lock:
        hist = _note_undo_history.get(note_path.name) or []
        if not hist:
            raise HTTPException(status_code=400, detail="نسخه قبلی برای بازگردانی وجود ندارد.")
        restored = hist.pop()
        can_undo = bool(hist)
        if not hist:
            _note_undo_history.pop(note_path.name, None)
    note_path.write_text(restored, encoding="utf-8")
    return {
        "filename": note_path.name,
        "content": restored,
        "can_undo": can_undo,
    }


@app.post("/api/vocab/add")
def api_vocab_add(payload: VocabAddRequest) -> dict[str, Any]:
    new_terms = normalize_vocabulary(payload.term)
    if not new_terms:
        raise HTTPException(status_code=400, detail="واژه معتبری وارد نشده است.")
    cfg = load_config()
    existing = normalize_vocabulary(cfg.get("custom_vocabulary"))
    existing_lower = {t.lower() for t in existing}
    added: list[str] = []
    for term in new_terms:
        if term.lower() not in existing_lower:
            existing.append(term)
            existing_lower.add(term.lower())
            added.append(term)
    saved = save_config({"custom_vocabulary": existing}) if added else cfg
    return {
        "custom_vocabulary": saved.get("custom_vocabulary", existing),
        "added": added,
    }


@app.get("/api/chats")
def api_list_chats() -> dict[str, Any]:
    return {"chats": list_chats()}


@app.post("/api/chats")
def api_create_chat(payload: ChatCreateRequest | None = None) -> dict[str, Any]:
    req = payload or ChatCreateRequest()
    return create_chat(
        title=req.title,
        note_filenames=req.note_filenames,
        model_pref=req.model_pref,
    )


@app.get("/api/chats/{chat_id}")
def api_get_chat(chat_id: str) -> dict[str, Any]:
    chat = get_chat(chat_id)
    if chat is None:
        raise HTTPException(status_code=404, detail="گفتگو پیدا نشد.")
    return chat


@app.patch("/api/chats/{chat_id}")
def api_update_chat(chat_id: str, payload: ChatUpdateRequest) -> dict[str, Any]:
    updated = update_chat(
        chat_id=chat_id,
        title=payload.title,
        note_filenames=payload.note_filenames,
        model_pref=payload.model_pref,
    )
    if updated is None:
        raise HTTPException(status_code=404, detail="گفتگو پیدا نشد.")
    return updated


@app.delete("/api/chats/{chat_id}")
def api_delete_chat(chat_id: str) -> dict[str, str]:
    if not delete_chat(chat_id):
        raise HTTPException(status_code=404, detail="گفتگو پیدا نشد.")
    return {"deleted": chat_id}


@app.post("/api/chats/{chat_id}/files")
def api_upload_chat_file(chat_id: str, file: UploadFile = File(...)) -> dict[str, Any]:
    if get_chat(chat_id) is None:
        raise HTTPException(status_code=404, detail="گفتگو پیدا نشد.")
    ext = Path(file.filename or "").suffix.lower()
    if ext not in ALLOWED_CHAT_FILE_EXTENSIONS:
        allowed_str = "، ".join(sorted(ALLOWED_CHAT_FILE_EXTENSIONS))
        raise HTTPException(
            status_code=400,
            detail=f"فرمت {ext or 'نامشخص'} پشتیبانی نمی‌شود. فرمت‌های مجاز: {allowed_str}",
        )
    raw_bytes = file.file.read(MAX_CUSTOM_FILE_BYTES + 1)
    if len(raw_bytes) > MAX_CUSTOM_FILE_BYTES:
        raise HTTPException(status_code=400, detail="حجم فایل نباید بیشتر از ۱۰ مگابایت باشد.")
    try:
        return add_custom_file(chat_id=chat_id, original_name=file.filename or "file.txt", raw_bytes=raw_bytes)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.delete("/api/chats/{chat_id}/files/{file_id}")
def api_delete_chat_file(chat_id: str, file_id: str) -> dict[str, str]:
    if not remove_custom_file(chat_id=chat_id, file_id=file_id):
        raise HTTPException(status_code=404, detail="فایل یا گفتگو پیدا نشد.")
    return {"deleted": file_id}


@app.post("/api/chat")
def api_direct_chat(payload: DirectChatRequest) -> dict[str, Any]:
    msgs = [{"role": m.role, "content": m.content} for m in payload.messages if (m.content or "").strip()]
    if not msgs:
        raise HTTPException(status_code=400, detail="پیامی برای ارسال وارد نشده است.")

    attached: list[dict[str, str]] = []
    skipped_notes: list[str] = []
    seen: set[str] = set()
    clean_note_names: list[str] = []
    for fname in (payload.note_filenames or [])[:12]:
        if fname in seen:
            continue
        seen.add(fname)
        clean_note_names.append(fname)
        np_path = _resolve_existing_note_path_optional(fname)
        if np_path is None:
            skipped_notes.append(fname)
            continue
        attached.append(
            {
                "filename": np_path.name,
                "content": np_path.read_text(encoding="utf-8"),
            }
        )

    active_chat_id = (payload.chat_id or "").strip() or None
    custom_files = get_chat_custom_files_for_llm(active_chat_id) if active_chat_id else []

    raw_model = (payload.llm_model or "").strip()
    if raw_model.lower() == "auto":
        cfg_override: dict[str, Any] | None = {"llm_model": "auto", "auto_fallback": True}
    elif raw_model:
        cfg_override = {"llm_model": raw_model}
    else:
        cfg_override = None

    try:
        res = direct_agent_chat(
            messages=msgs,
            attached_notes=attached,
            custom_files=custom_files,
            missing_notes=skipped_notes,
            config_override=cfg_override,
        )
        chat_summary: dict[str, Any] | None = None
        last_user_msg = next((m["content"] for m in reversed(msgs) if m["role"].lower() == "user"), msgs[-1]["content"])
        model_pref = raw_model or "auto"
        if active_chat_id:
            chat_summary = append_exchange(
                chat_id=active_chat_id,
                user_text=last_user_msg,
                assistant_text=res["reply"],
                model_used=res["model"],
                note_filenames=clean_note_names,
                model_pref=model_pref,
            )
            if chat_summary is None and payload.save_to_history:
                created = create_chat(note_filenames=clean_note_names, model_pref=model_pref)
                chat_summary = append_exchange(
                    chat_id=created["id"],
                    user_text=last_user_msg,
                    assistant_text=res["reply"],
                    model_used=res["model"],
                    note_filenames=clean_note_names,
                    model_pref=model_pref,
                )
        elif payload.save_to_history:
            created = create_chat(note_filenames=clean_note_names, model_pref=model_pref)
            chat_summary = append_exchange(
                chat_id=created["id"],
                user_text=last_user_msg,
                assistant_text=res["reply"],
                model_used=res["model"],
                note_filenames=clean_note_names,
                model_pref=model_pref,
            )
        response: dict[str, Any] = {
            "reply": res["reply"],
            "model": res["model"],
            "attached_count": len(attached),
            "custom_files_count": len(custom_files),
            "skipped_notes": skipped_notes,
        }
        if chat_summary is not None:
            response["chat"] = chat_summary
        return response
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"خطا در گفتگو با دستیار: {exc}") from exc


@app.delete("/api/notes/{filename}")
def api_delete_note(filename: str) -> dict[str, str]:
    note_path = _safe_note_path(filename)
    note_path.unlink()
    with _note_undo_lock:
        _note_undo_history.pop(note_path.name, None)
    return {"deleted": filename}
