"""Gemini Live API real-time WebSocket transcription session manager with auto-reconnect."""

from __future__ import annotations

import asyncio
import contextlib
import threading
import time
import wave
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

from google import genai
from google.genai import types

from src.gemini_pipeline import process_audio_file, synthesize_live_transcript
from src.live_audio import DualAudioCapture, TARGET_RATE
from src.logging_setup import LOG_DIR, get_logger
from src.settings import INPUT_DIR, ensure_directories, get_api_key, load_config, normalize_vocabulary

MAX_WS_LIFETIME_SEC = 520.0  # rotate seamlessly before 10-minute session limit
LIVE_RECORDINGS_DIR = INPUT_DIR / "live_recordings"
LIVE_AUTOSAVE_PATH = LOG_DIR / "live_autosave.txt"


class LiveTranscriptionManager:
    """Manages live dual-audio streaming over Gemini Live API and post-session note generation."""

    def __init__(self) -> None:
        self._state_lock = threading.Lock()
        self._subscribers_lock = threading.Lock()
        self._subscribers: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]] = set()

        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._audio_queue: asyncio.Queue[bytes | None] | None = None
        self._stop_async: asyncio.Event | None = None
        self._capture: DualAudioCapture | None = None
        self._wav_file: wave.Wave_write | None = None
        self._recording_path: Path | None = None
        self._last_broadcast_ts = 0.0
        self._last_autosave_ts = 0.0

        self._committed_segments: list[str] = []
        self._current_ws_text: str = ""
        self._state: dict[str, Any] = self._blank_state()
        self._options: dict[str, Any] = {}

    @staticmethod
    def _blank_state() -> dict[str, Any]:
        return {
            "status": "idle",
            "session_title": "",
            "live_model": "gemini-3.5-transcribe-live",
            "live_mode": "VERBATIM",
            "source_mode": "both",
            "template": "meeting_notes",
            "started_at": None,
            "elapsed_sec": 0,
            "mic_level": 0,
            "system_level": 0,
            "final_text": "",
            "interim_text": "",
            "word_count": 0,
            "reconnect_count": 0,
            "recording_filename": None,
            "output_note_filename": None,
            "error": None,
        }

    def get_state(self) -> dict[str, Any]:
        """Return a thread-safe snapshot of current live session state."""
        with self._state_lock:
            snap = dict(self._state)
            if snap["status"] in {"connecting", "listening", "reconnecting"} and snap["started_at"]:
                snap["elapsed_sec"] = max(0, int(round(time.time() - float(snap["started_at"]))))
            return snap

    def subscribe(self, loop: asyncio.AbstractEventLoop) -> asyncio.Queue[dict[str, Any]]:
        """Register an async queue for real-time state updates."""
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=40)
        with self._subscribers_lock:
            self._subscribers.add((loop, q))
        return q

    def unsubscribe(self, q: asyncio.Queue[dict[str, Any]]) -> None:
        with self._subscribers_lock:
            self._subscribers = {(lp, sq) for (lp, sq) in self._subscribers if sq is not q}

    def _broadcast(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and (now - self._last_broadcast_ts) < 0.22:
            return
        self._last_broadcast_ts = now
        snap = self.get_state()
        with self._subscribers_lock:
            targets = list(self._subscribers)
        for lp, q in targets:
            if lp.is_closed():
                continue

            def _push(target_q=q, item=snap) -> None:
                if target_q.full():
                    with contextlib.suppress(asyncio.QueueEmpty):
                        target_q.get_nowait()
                with contextlib.suppress(asyncio.QueueFull):
                    target_q.put_nowait(item)

            with contextlib.suppress(RuntimeError):
                lp.call_soon_threadsafe(_push)

    def _rebuild_final_text_locked(self) -> None:
        parts = [s for s in [*self._committed_segments, self._current_ws_text] if s]
        combined = "\n\n".join(parts)
        self._state["final_text"] = combined
        self._state["word_count"] = len(combined.split()) if combined else 0

    def _autosave_transcript(self, text: str, force: bool = False) -> None:
        clean = (text or "").strip()
        if not clean:
            return
        now = time.monotonic()
        if not force and (now - self._last_autosave_ts) < 5.0:
            return
        self._last_autosave_ts = now
        try:
            LIVE_AUTOSAVE_PATH.parent.mkdir(parents=True, exist_ok=True)
            LIVE_AUTOSAVE_PATH.write_text(clean + "\n", encoding="utf-8")
        except OSError:
            pass

    def _on_audio_frame(self, pcm_bytes: bytes, mic_level: int, sys_level: int) -> None:
        with self._state_lock:
            self._state["mic_level"] = mic_level
            self._state["system_level"] = sys_level
        self._write_wav_bytes(pcm_bytes)
        self._push_pcm_to_loop(pcm_bytes)
        self._broadcast(force=False)

    def _write_wav_bytes(self, pcm_bytes: bytes) -> None:
        if self._wav_file is not None and pcm_bytes:
            try:
                self._wav_file.writeframes(pcm_bytes)
            except Exception:
                pass

    def _push_pcm_to_loop(self, pcm_bytes: bytes | None) -> None:
        lp = self._loop
        aq = self._audio_queue
        if lp is None or aq is None or lp.is_closed():
            return

        def _enqueue() -> None:
            if aq.full():
                with contextlib.suppress(asyncio.QueueEmpty):
                    aq.get_nowait()
            with contextlib.suppress(asyncio.QueueFull):
                aq.put_nowait(pcm_bytes)

        with contextlib.suppress(RuntimeError):
            lp.call_soon_threadsafe(_enqueue)

    def feed_pcm_bytes(self, pcm_bytes: bytes) -> None:
        """Feed external 16kHz 16-bit mono PCM bytes (primarily for automated testing)."""
        self._write_wav_bytes(pcm_bytes)
        self._push_pcm_to_loop(pcm_bytes)

    def flush_external_audio(self) -> None:
        """Signal end of external audio stream."""
        self._push_pcm_to_loop(None)

    def _open_wav_writer(self, title: str) -> str | None:
        try:
            LIVE_RECORDINGS_DIR.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
            raw_title = (title or "").strip() or "live"
            safe = "".join(ch if ch not in '<>:"/\\|?*' else "_" for ch in raw_title).strip() or "live"
            wav_path = LIVE_RECORDINGS_DIR / f"{safe}_{stamp}.wav"
            wf = wave.open(str(wav_path), "wb")
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(TARGET_RATE)
            self._wav_file = wf
            self._recording_path = wav_path
            get_logger().info("ضبط هم‌زمان صوت زنده در فایل: %s", wav_path.relative_to(INPUT_DIR.parent))
            return wav_path.name
        except Exception as exc:
            self._recording_path = None
            get_logger().warning("امکان باز کردن فایل ضبط صوت نبود: %s", exc)
            return None

    def _close_wav_writer(self) -> None:
        if self._wav_file is not None:
            try:
                self._wav_file.close()
            except Exception:
                pass
            self._wav_file = None

    def start(self, options: dict[str, Any] | None = None) -> dict[str, Any]:
        """Start a new live transcription session."""
        opts = dict(options or {})
        cfg = load_config()
        api_key = get_api_key()
        ensure_directories()

        with self._state_lock:
            if self._state["status"] in {"connecting", "listening", "reconnecting", "retranscribing", "summarizing"}:
                raise RuntimeError("یک جلسه زنده هم‌اکنون در حال اجراست.")

            live_model = str(opts.get("live_model") or "gemini-3.5-transcribe-live").strip()
            live_mode = str(opts.get("live_mode") or "VERBATIM").upper()
            if live_mode not in {"SMART", "VERBATIM"}:
                live_mode = "VERBATIM"
            source_mode = str(opts.get("source_mode") or "both")
            if source_mode not in {"both", "mic", "system"}:
                source_mode = "both"

            session_title = str(opts.get("session_title") or "").strip()
            template = str(opts.get("template") or cfg.get("template") or "meeting_notes")
            save_audio = bool(opts.get("save_audio", True))
            auto_summarize = bool(opts.get("auto_summarize", True))
            high_accuracy_retranscribe = bool(opts.get("high_accuracy_retranscribe", True))
            external_audio = bool(opts.get("external_audio", False))

            self._committed_segments = []
            self._current_ws_text = ""
            self._last_autosave_ts = 0.0
            self._recording_path = None
            rec_name = self._open_wav_writer(session_title) if save_audio else None

            self._options = {
                "api_key": api_key,
                "live_model": live_model,
                "live_mode": live_mode,
                "source_mode": source_mode,
                "mic_index": opts.get("mic_index"),
                "loopback_index": opts.get("loopback_index"),
                "language_code": str(opts.get("language_code") or cfg.get("language_code") or "fa-IR").strip(),
                "custom_vocabulary": normalize_vocabulary(
                    opts.get("custom_vocabulary") if opts.get("custom_vocabulary") is not None else cfg.get("custom_vocabulary")
                ),
                "speaker_hints": str(opts.get("speaker_hints") if opts.get("speaker_hints") is not None else cfg.get("speaker_hints") or ""),
                "meeting_context": str(opts.get("meeting_context") if opts.get("meeting_context") is not None else cfg.get("meeting_context") or ""),
                "llm_model": str(opts.get("llm_model") or cfg.get("llm_model") or "gemini-4-hydrogen"),
                "template": template,
                "session_title": session_title,
                "auto_summarize": auto_summarize,
                "high_accuracy_retranscribe": high_accuracy_retranscribe,
                "external_audio": external_audio,
            }

            self._state = {
                **self._blank_state(),
                "status": "connecting",
                "session_title": session_title,
                "live_model": live_model,
                "live_mode": live_mode,
                "source_mode": source_mode,
                "template": template,
                "started_at": time.time(),
                "recording_filename": rec_name,
            }

        ready_evt = threading.Event()
        start_error: list[Exception] = []

        def _runner() -> None:
            loop = asyncio.new_event_loop()
            asyncio.set_event_loop(loop)
            self._loop = loop
            self._audio_queue = asyncio.Queue(maxsize=120)
            self._stop_async = asyncio.Event()
            ready_evt.set()
            try:
                loop.run_until_complete(self._session_loop())
            except Exception as exc:
                start_error.append(exc)
                get_logger().error("خطا در جلسه زنده جمنای: %s", exc)
                with self._state_lock:
                    self._state["status"] = "error"
                    self._state["error"] = str(exc)
                self._broadcast(force=True)
            finally:
                loop.close()
                self._loop = None

        self._thread = threading.Thread(target=_runner, name="gemini-live-session", daemon=True)
        self._thread.start()
        ready_evt.wait(timeout=3.0)

        if not self._options["external_audio"]:
            try:
                cap = DualAudioCapture(
                    source_mode=self._options["source_mode"],
                    mic_index=self._options["mic_index"],
                    loopback_index=self._options["loopback_index"],
                    on_pcm_frame=self._on_audio_frame,
                )
                cap.start()
                self._capture = cap
            except Exception as exc:
                self._signal_async_stop()
                if self._thread is not None:
                    self._thread.join(timeout=4.0)
                self._close_wav_writer()
                with self._state_lock:
                    self._state["status"] = "error"
                    self._state["error"] = str(exc)
                self._broadcast(force=True)
                raise

        get_logger().info(
            "جلسه تبدیل زنده آغاز شد | مدل: %s | حالت: %s | منبع صدا: %s",
            self._options["live_model"],
            self._options["live_mode"],
            self._options["source_mode"],
        )
        self._broadcast(force=True)
        return self.get_state()

    def _signal_async_stop(self) -> None:
        lp = self._loop
        ev = self._stop_async
        if lp is not None and ev is not None and not lp.is_closed():
            with contextlib.suppress(RuntimeError):
                lp.call_soon_threadsafe(ev.set)
        self._push_pcm_to_loop(None)

    async def _session_loop(self) -> None:
        logger = get_logger()
        opts = self._options
        client = genai.Client(api_key=opts["api_key"], http_options={"api_version": "v1beta"})

        audio_cfg_kwargs: dict[str, Any] = {
            "language_codes": [opts["language_code"]] if opts["language_code"] else [],
            "mode": opts["live_mode"],
        }
        if opts["custom_vocabulary"]:
            audio_cfg_kwargs["custom_vocabulary"] = opts["custom_vocabulary"][:1000]

        live_config = types.LiveConnectConfig(
            response_modalities=["TEXT"],
            realtime_input_config=types.RealtimeInputConfig(
                automatic_activity_detection=types.AutomaticActivityDetection(
                    disabled=False,
                    start_of_speech_sensitivity=types.StartSensitivity.START_SENSITIVITY_HIGH,
                    end_of_speech_sensitivity=types.EndSensitivity.END_SENSITIVITY_LOW,
                    prefix_padding_ms=300,
                    silence_duration_ms=700,
                )
            ),
            input_audio_transcription=types.AudioTranscriptionConfig(**audio_cfg_kwargs),
        )

        stop_ev = self._stop_async
        aq = self._audio_queue
        assert stop_ev is not None and aq is not None

        while not stop_ev.is_set():
            rotate_ev = asyncio.Event()
            ws_started = time.monotonic()

            try:
                async with client.aio.live.connect(model=opts["live_model"], config=live_config) as session:
                    with self._state_lock:
                        self._state["status"] = "listening"
                        self._state["error"] = None
                    self._broadcast(force=True)

                    async def _receive_loop() -> None:
                        try:
                            while not stop_ev.is_set() and not rotate_ev.is_set():
                                async for msg in session.receive():
                                    if getattr(msg, "go_away", None):
                                        logger.info("سیگنال GoAway از سرور زنده دریافت شد؛ آماده‌سازی تمدید اتصال...")
                                        rotate_ev.set()
                                        return
                                    sc = getattr(msg, "server_content", None)
                                    if not sc:
                                        continue
                                    inter = getattr(sc, "interim_input_transcription", None)
                                    final = getattr(sc, "input_transcription", None)
                                    changed = False
                                    snap_text = ""
                                    with self._state_lock:
                                        if inter is not None:
                                            self._state["interim_text"] = (getattr(inter, "text", None) or "").strip()
                                            changed = True
                                        if final is not None:
                                            txt = (getattr(final, "text", None) or "").strip()
                                            if opts["live_mode"] == "SMART":
                                                prev = self._current_ws_text
                                                if not txt:
                                                    if prev:
                                                        logger.warning(
                                                            "پاسخ خالی در حالت SMART برای جلوگیری از پاک‌شدن متن قبلی نادیده گرفته شد."
                                                        )
                                                elif prev and len(txt) < int(len(prev) * 0.6) and (len(prev) - len(txt)) >= 30:
                                                    logger.warning(
                                                        "کاهش ناگهانی متن SMART (%d -> %d کاراکتر)؛ متن قبلی آرشیو شد.",
                                                        len(prev),
                                                        len(txt),
                                                    )
                                                    self._committed_segments.append(prev)
                                                    self._current_ws_text = txt
                                                else:
                                                    self._current_ws_text = txt
                                            elif txt:
                                                self._current_ws_text = (
                                                    f"{self._current_ws_text} {txt}".strip()
                                                    if self._current_ws_text
                                                    else txt
                                                )
                                            self._state["interim_text"] = ""
                                            self._rebuild_final_text_locked()
                                            snap_text = self._state["final_text"]
                                            changed = True
                                    if snap_text:
                                        self._autosave_transcript(snap_text)
                                    if changed:
                                        self._broadcast(force=True)
                                    if stop_ev.is_set() or rotate_ev.is_set():
                                        return
                        except asyncio.CancelledError:
                            raise
                        except Exception as exc:
                            if not stop_ev.is_set() and not rotate_ev.is_set():
                                logger.warning("ارتباط WebSocket زنده قطع شد (%s)؛ تلاش برای اتصال مجدد...", str(exc)[:140])
                                rotate_ev.set()

                    async def _send_loop() -> None:
                        try:
                            while not stop_ev.is_set() and not rotate_ev.is_set():
                                if time.monotonic() - ws_started >= MAX_WS_LIFETIME_SEC:
                                    logger.info("رسیدن به بازه تمدید ۸.۵ دقیقه‌ای Live API؛ بازگشایی اتصال تازه...")
                                    rotate_ev.set()
                                    return
                                try:
                                    chunk = await asyncio.wait_for(aq.get(), timeout=0.35)
                                except asyncio.TimeoutError:
                                    continue
                                if chunk is None:
                                    with contextlib.suppress(Exception):
                                        await session.send_realtime_input(audio_stream_end=True)
                                    return
                                await session.send_realtime_input(
                                    audio=types.Blob(data=chunk, mime_type="audio/pcm;rate=16000")
                                )
                        except asyncio.CancelledError:
                            raise
                        except Exception as exc:
                            if not stop_ev.is_set() and not rotate_ev.is_set():
                                logger.warning("خطا در ارسال صوت زنده (%s)؛ تمدید اتصال...", str(exc)[:140])
                                rotate_ev.set()

                    recv_task = asyncio.create_task(_receive_loop())
                    send_task = asyncio.create_task(_send_loop())

                    while not stop_ev.is_set() and not rotate_ev.is_set() and not recv_task.done():
                        await asyncio.sleep(0.15)

                    with contextlib.suppress(Exception):
                        await session.send_realtime_input(audio_stream_end=True)

                    # Give the server a brief moment to deliver trailing finalized text
                    drain_sec = 2.0 if stop_ev.is_set() else 0.7
                    try:
                        await asyncio.wait_for(asyncio.shield(recv_task), timeout=drain_sec)
                    except (asyncio.TimeoutError, Exception):
                        pass

                    for task in (send_task, recv_task):
                        if not task.done():
                            task.cancel()
                            with contextlib.suppress(asyncio.CancelledError, Exception):
                                await task

            except Exception as exc:
                if stop_ev.is_set():
                    break
                logger.warning("خطا در اتصال زنده (%s)؛ تلاش مجدد تا ۲ ثانیه...", str(exc)[:180])
                with self._state_lock:
                    self._state["status"] = "reconnecting"
                    self._state["error"] = f"تلاش برای اتصال مجدد: {str(exc)[:140]}"
                self._broadcast(force=True)
                await asyncio.sleep(2.0)

            with self._state_lock:
                if self._current_ws_text:
                    self._committed_segments.append(self._current_ws_text)
                    self._current_ws_text = ""
                elif self._state["interim_text"]:
                    self._committed_segments.append(self._state["interim_text"])
                    self._state["interim_text"] = ""
                self._rebuild_final_text_locked()
                reconnect_snap = self._state["final_text"]
                if not stop_ev.is_set():
                    self._state["reconnect_count"] = int(self._state["reconnect_count"]) + 1
                    self._state["status"] = "reconnecting"
            if reconnect_snap:
                self._autosave_transcript(reconnect_snap, force=True)
            self._broadcast(force=True)

            if not stop_ev.is_set():
                await asyncio.sleep(0.25)

    def stop(self, generate_note: bool | None = None) -> dict[str, Any]:
        """Stop audio capture and live WebSocket, then optionally synthesize a Markdown note."""
        logger = get_logger()
        if self._capture is not None:
            self._capture.stop()
            self._capture = None

        self._signal_async_stop()
        if self._thread is not None:
            self._thread.join(timeout=8.0)
            self._thread = None

        self._close_wav_writer()
        rec_path = self._recording_path
        self._recording_path = None

        with self._state_lock:
            self._state["mic_level"] = 0
            self._state["system_level"] = 0
            if self._state["started_at"]:
                self._state["elapsed_sec"] = max(0, int(round(time.time() - float(self._state["started_at"]))))
            final_text = self._state["final_text"].strip()
            elapsed = float(self._state["elapsed_sec"] or 0)
            opts = dict(self._options)

        if final_text:
            self._autosave_transcript(final_text, force=True)

        should_summarize = (
            generate_note if generate_note is not None else bool(opts.get("auto_summarize", True))
        )
        can_retranscribe = (
            bool(opts.get("high_accuracy_retranscribe", True))
            and rec_path is not None
            and rec_path.exists()
            and rec_path.stat().st_size > 16_000
        )

        if should_summarize and (final_text or can_retranscribe):
            generated = False
            pass2_err: Exception | None = None
            if can_retranscribe and rec_path is not None:
                with self._state_lock:
                    self._state["status"] = "retranscribing"
                self._broadcast(force=True)
                logger.info(
                    "آغاز گذر دوم (Two-Pass): بازشنوایی دقیق فایل صوتی ضبط‌شده با مدل آفلاین و تفکیک گویندگان..."
                )
                try:
                    res = process_audio_file(
                        rec_path,
                        config_override={
                            "mode": "transcribe_then_refine",
                            "template": opts.get("template"),
                            "llm_model": opts.get("llm_model"),
                            "language_code": opts.get("language_code"),
                            "speaker_hints": opts.get("speaker_hints"),
                            "meeting_context": opts.get("meeting_context"),
                            "custom_vocabulary": opts.get("custom_vocabulary"),
                        },
                        title_override=str(opts.get("session_title") or "").strip() or "جلسه_زنده",
                        note_heading_prefix="یادداشت جلسه زنده",
                        mode_label_override="تبدیل زنده (Live API) + بازشنوایی دقیق دوگذری (Two-Pass)",
                        record_processed_state=False,
                    )
                    with self._state_lock:
                        self._state["output_note_filename"] = res["output_filename"]
                        self._state["status"] = "idle"
                        self._state["started_at"] = None
                    generated = True
                except Exception as exc:
                    pass2_err = exc
                    logger.warning(
                        "گذر دوم با خطا مواجه شد (%s)؛ بازگشت خودکار به متن زنده...",
                        exc,
                    )

            if not generated:
                if final_text:
                    with self._state_lock:
                        self._state["status"] = "summarizing"
                    self._broadcast(force=True)
                    try:
                        res = synthesize_live_transcript(
                            transcript_text=final_text,
                            config_override={
                                "template": opts.get("template"),
                                "llm_model": opts.get("llm_model"),
                                "language_code": opts.get("language_code"),
                                "speaker_hints": opts.get("speaker_hints"),
                                "meeting_context": opts.get("meeting_context"),
                                "custom_vocabulary": opts.get("custom_vocabulary"),
                            },
                            session_title=str(opts.get("session_title") or ""),
                            duration_sec=elapsed,
                            live_model=str(opts.get("live_model") or "gemini-3.5-transcribe-live"),
                        )
                        with self._state_lock:
                            self._state["output_note_filename"] = res["output_filename"]
                            self._state["status"] = "idle"
                            self._state["started_at"] = None
                    except Exception as exc:
                        logger.error("خطا در ساخت یادداشت جلسه زنده: %s", exc)
                        with self._state_lock:
                            self._state["status"] = "error"
                            self._state["error"] = str(exc)
                            self._state["started_at"] = None
                elif pass2_err is not None:
                    logger.error("خطا در ساخت یادداشت جلسه زنده: %s", pass2_err)
                    with self._state_lock:
                        self._state["status"] = "error"
                        self._state["error"] = str(pass2_err)
                        self._state["started_at"] = None
        else:
            with self._state_lock:
                if self._state["status"] != "error":
                    self._state["status"] = "idle"
                self._state["started_at"] = None

        self._broadcast(force=True)
        return self.get_state()
