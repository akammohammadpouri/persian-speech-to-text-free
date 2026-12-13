"""Smart folder watcher for input_audio/ with write-stability checks and multi-file concurrency."""

from __future__ import annotations

import queue
import threading
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

from src.gemini_pipeline import process_audio_file
from src.logging_setup import get_logger
from src.settings import (
    INPUT_DIR,
    SUPPORTED_EXTENSIONS,
    ensure_directories,
    is_file_processed,
    load_config,
)

JobUpdateCallback = Callable[[dict[str, Any]], None]
MAX_POOL_THREADS = 3


def is_supported_audio_file(path: Path) -> bool:
    """Return True if path is a supported non-temporary audio/video file."""
    name = path.name
    if name.startswith(".") or name.startswith("~$"):
        return False
    lower = name.lower()
    if lower.endswith((".tmp", ".part", ".crdownload", ".uploading")):
        return False
    return path.suffix.lower() in SUPPORTED_EXTENSIONS


def scan_unprocessed_files() -> list[Path]:
    """Return sorted list of supported files in input_audio/ not yet recorded in state."""
    ensure_directories()
    files = [
        p
        for p in INPUT_DIR.iterdir()
        if p.is_file() and is_supported_audio_file(p) and not is_file_processed(p)
    ]
    return sorted(files, key=lambda p: p.stat().st_mtime)


def wait_for_file_stable(file_path: Path, timeout_sec: float = 120.0) -> bool:
    """Wait until file size is positive and unchanged across two checks (1.5s apart)."""
    deadline = time.time() + timeout_sec
    prev_size = -1
    while time.time() < deadline:
        if not file_path.exists():
            return False
        try:
            size = file_path.stat().st_size
        except OSError:
            size = -1
        if size > 0 and size == prev_size:
            return True
        prev_size = size
        time.sleep(1.5)
    return file_path.exists() and file_path.stat().st_size > 0


def compute_eta_seconds(elapsed_sec: float, percent: int) -> int | None:
    """Estimate remaining seconds once progress >= 8%."""
    if percent < 8 or elapsed_sec < 2.0:
        return None
    if percent >= 100:
        return 0
    return max(0, int(round(elapsed_sec * (100 - percent) / percent)))


class _FolderEventHandler(FileSystemEventHandler):
    def __init__(self, on_candidate: Callable[[Path], None]) -> None:
        super().__init__()
        self._on_candidate = on_candidate

    def on_created(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self._on_candidate(Path(str(event.src_path)))

    def on_moved(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            self._on_candidate(Path(str(event.dest_path)))


class SmartFolderWatcher:
    """Watches input_audio/ and processes arriving files with configurable concurrency (1-3)."""

    def __init__(
        self,
        on_job_update: JobUpdateCallback | None = None,
        scan_existing_on_start: bool = False,
    ) -> None:
        ensure_directories()
        self._on_job_update = on_job_update
        self._scan_existing_on_start = scan_existing_on_start
        self._queue: queue.Queue[tuple[str, Path, dict[str, Any] | None]] = queue.Queue()
        self._queued_paths: set[Path] = set()
        self._suppressed_fs_paths: set[Path] = set()
        self._lock = threading.Lock()
        self._active_lock = threading.Condition()
        self._active_workers = 0
        self._max_concurrent = int(load_config().get("max_concurrent_jobs", 2))
        self._stop_event = threading.Event()
        self._observer: Any = None
        self._workers: list[threading.Thread] = []
        self._running = False

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def max_concurrency(self) -> int:
        with self._active_lock:
            return self._max_concurrent

    def set_max_concurrency(self, value: int) -> None:
        """Update concurrency limit (1..3) live for waiting and subsequent jobs."""
        clamped = max(1, min(MAX_POOL_THREADS, int(value)))
        with self._active_lock:
            self._max_concurrent = clamped
            self._active_lock.notify_all()
        get_logger().info("تعداد پردازش هم‌زمان فایل‌ها تنظیم شد روی: %d", clamped)

    def _emit(self, job: dict[str, Any]) -> None:
        if self._on_job_update is not None:
            self._on_job_update(job)

    def enqueue_file(
        self,
        file_path: Path,
        config_override: dict[str, Any] | None = None,
        force: bool = False,
    ) -> str | None:
        """Queue a file for processing if supported and not already queued/processed."""
        file_path = Path(file_path)
        if not is_supported_audio_file(file_path):
            return None
        if not force and file_path.exists() and is_file_processed(file_path):
            return None

        resolved = file_path.resolve()
        with self._lock:
            if resolved in self._queued_paths:
                return None
            self._queued_paths.add(resolved)

        job_id = uuid.uuid4().hex[:10]
        get_logger().info("فایل به صف اضافه شد (%s): %s", job_id, file_path.name)
        self._emit(
            {
                "id": job_id,
                "filename": file_path.name,
                "status": "queued",
                "stage": "queue",
                "percent": 0,
                "message": "در صف پردازش قرار گرفت...",
                "chunk_index": None,
                "chunk_total": None,
                "live_preview": None,
                "started_at": None,
                "elapsed_sec": 0,
                "eta_sec": None,
                "created_at": datetime.now().isoformat(timespec="seconds"),
                "output_filename": None,
                "duration_formatted": None,
                "model": None,
                "error": None,
            }
        )
        self._queue.put((job_id, resolved, config_override))
        return job_id

    def scan_now(self) -> list[str]:
        """Enqueue all unprocessed files currently in input_audio/."""
        job_ids: list[str] = []
        for p in scan_unprocessed_files():
            jid = self.enqueue_file(p)
            if jid:
                job_ids.append(jid)
        return job_ids

    def _on_fs_candidate(self, path: Path) -> None:
        if not is_supported_audio_file(path):
            return
        resolved = path.resolve()
        with self._lock:
            if resolved in self._suppressed_fs_paths:
                return
        self.enqueue_file(path)

    def submit_uploaded_file(
        self,
        temp_path: Path,
        dest_path: Path,
        config_override: dict[str, Any] | None = None,
    ) -> str:
        """Atomically move an uploaded temp file into input_audio/ and queue it once."""
        self.ensure_worker_only()
        resolved = dest_path.resolve()
        with self._lock:
            self._suppressed_fs_paths.add(resolved)
        try:
            temp_path.replace(dest_path)
            job_id = self.enqueue_file(dest_path, config_override=config_override, force=True)
            if not job_id:
                raise RuntimeError("فایل در صف قرار نگرفت (پسوند پشتیبانی نمی‌شود).")
            return job_id
        finally:
            def _release() -> None:
                time.sleep(2.5)
                with self._lock:
                    self._suppressed_fs_paths.discard(resolved)

            threading.Thread(target=_release, daemon=True).start()

    def _worker_loop(self) -> None:
        logger = get_logger()
        while not self._stop_event.is_set():
            with self._active_lock:
                while self._active_workers >= self._max_concurrent and not self._stop_event.is_set():
                    self._active_lock.wait(timeout=0.5)
                if self._stop_event.is_set():
                    return
                self._active_workers += 1

            got_item = False
            try:
                try:
                    job_id, file_path, config_override = self._queue.get(timeout=0.5)
                    got_item = True
                except queue.Empty:
                    continue

                started_at = time.time()
                created_at = datetime.now().isoformat(timespec="seconds")
                last_preview: str | None = None
                base_job = {
                    "id": job_id,
                    "filename": file_path.name,
                    "created_at": created_at,
                    "started_at": started_at,
                    "output_filename": None,
                    "duration_formatted": None,
                    "model": None,
                    "error": None,
                }
                try:
                    self._emit(
                        {
                            **base_job,
                            "status": "processing",
                            "stage": "waiting_file",
                            "percent": 2,
                            "message": "در حال اطمینان از اتمام کپی/ضبط فایل...",
                            "chunk_index": None,
                            "chunk_total": None,
                            "live_preview": None,
                            "elapsed_sec": 0,
                            "eta_sec": None,
                        }
                    )
                    if not wait_for_file_stable(file_path):
                        raise RuntimeError("فایل پیش از شروع پردازش حذف شد یا قابل خواندن نیست.")

                    def _progress(info: dict[str, Any]) -> None:
                        nonlocal last_preview
                        if info.get("live_preview"):
                            last_preview = info["live_preview"]
                        elapsed = max(0.0, time.time() - started_at)
                        pct = int(info.get("percent", 0))
                        self._emit(
                            {
                                **base_job,
                                "status": "processing",
                                "stage": info.get("stage", "processing"),
                                "percent": pct,
                                "message": info.get("message", ""),
                                "chunk_index": info.get("chunk_index"),
                                "chunk_total": info.get("chunk_total"),
                                "live_preview": last_preview,
                                "elapsed_sec": int(round(elapsed)),
                                "eta_sec": compute_eta_seconds(elapsed, pct),
                            }
                        )

                    result = process_audio_file(
                        file_path,
                        config_override=config_override,
                        progress_cb=_progress,
                    )
                    elapsed_final = int(round(max(0.0, time.time() - started_at)))
                    self._emit(
                        {
                            **base_job,
                            "status": "completed",
                            "stage": "done",
                            "percent": 100,
                            "message": f"تکمیل شد ({result['duration_formatted']} | {result['model']})",
                            "chunk_index": None,
                            "chunk_total": None,
                            "live_preview": last_preview,
                            "elapsed_sec": elapsed_final,
                            "eta_sec": 0,
                            "output_filename": result["output_filename"],
                            "duration_formatted": result["duration_formatted"],
                            "model": result["model"],
                        }
                    )
                except Exception as exc:
                    elapsed_final = int(round(max(0.0, time.time() - started_at)))
                    logger.error("خطا در پردازش فایل %s: %s", file_path.name, exc)
                    self._emit(
                        {
                            **base_job,
                            "status": "failed",
                            "stage": "error",
                            "percent": 0,
                            "message": str(exc),
                            "chunk_index": None,
                            "chunk_total": None,
                            "live_preview": last_preview,
                            "elapsed_sec": elapsed_final,
                            "eta_sec": 0,
                            "error": str(exc),
                        }
                    )
                finally:
                    with self._lock:
                        self._queued_paths.discard(file_path)
                    self._queue.task_done()
            finally:
                with self._active_lock:
                    self._active_workers = max(0, self._active_workers - 1)
                    self._active_lock.notify_all()
                if not got_item:
                    time.sleep(0.05)

    def ensure_worker_only(self) -> None:
        """Ensure background worker pool threads are running."""
        alive = [t for t in self._workers if t.is_alive()]
        if len(alive) < MAX_POOL_THREADS:
            self._stop_event.clear()
            for idx in range(len(alive), MAX_POOL_THREADS):
                t = threading.Thread(target=self._worker_loop, name=f"worker-{idx+1}", daemon=True)
                t.start()
                alive.append(t)
        self._workers = alive

    def start(self) -> None:
        """Start worker pool and filesystem observer."""
        if self._running:
            return
        ensure_directories()
        self.ensure_worker_only()

        observer = Observer()
        observer.schedule(_FolderEventHandler(self._on_fs_candidate), str(INPUT_DIR), recursive=False)
        observer.start()
        self._observer = observer
        self._running = True
        get_logger().info("پایش هوشمند پوشه input_audio فعال شد (حداکثر هم‌زمانی: %d).", self.max_concurrency)

        if self._scan_existing_on_start:
            self.scan_now()

    def stop_observer_only(self) -> None:
        """Stop filesystem watcher while keeping manual upload worker operational."""
        if self._observer is not None:
            self._observer.stop()
            self._observer.join(timeout=5)
            self._observer = None
        self._running = False
        get_logger().info("پایش خودکار پوشه متوقف شد.")

    def stop(self) -> None:
        """Stop both filesystem observer and worker threads."""
        self.stop_observer_only()
        self._stop_event.set()
        with self._active_lock:
            self._active_lock.notify_all()
        for t in self._workers:
            t.join(timeout=3)
        self._workers.clear()
