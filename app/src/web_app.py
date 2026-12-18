"""FastAPI backend for the Persian Meeting Transcription & Notes local web UI."""

from __future__ import annotations

import asyncio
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


@app.get("/api/status")
def get_status() -> dict[str, Any]:
    ensure_directories()
    input_files = [
        p for p in INPUT_DIR.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_EXTENSIONS
    ]
    note_files = [p for p in OUTPUT_DIR.iterdir() if p.is_file() and p.suffix.lower() == ".md"]
    unprocessed = scan_unprocessed_files()
    models_info = get_available_models(force_refresh=False)
    return {
        "has_api_key": has_api_key(),
        "watcher_running": watcher.is_running,
        "max_concurrent_jobs": watcher.max_concurrency,
        "input_count": len(input_files),
        "unprocessed_count": len(unprocessed),
        "output_count": len(note_files),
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
    return {
        "filename": note_path.name,
        "content": note_path.read_text(encoding="utf-8"),
    }


@app.get("/api/notes/{filename}/download")
def api_download_note(filename: str) -> PlainTextResponse:
    note_path = _safe_note_path(filename)
    ascii_fallback = note_path.name.encode("ascii", errors="ignore").decode("ascii").strip() or "meeting_note.md"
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


@app.delete("/api/notes/{filename}")
def api_delete_note(filename: str) -> dict[str, str]:
    note_path = _safe_note_path(filename)
    note_path.unlink()
    return {"deleted": filename}
