"""Windows microphone & WASAPI system audio loopback capture mixed to 16kHz mono PCM."""

from __future__ import annotations

import threading
import time
from collections import deque
from typing import Any, Callable

import numpy as np
import pyaudiowpatch as pyaudio

from src.logging_setup import get_logger

TARGET_RATE = 16000
FRAME_MS = 100
FRAME_SAMPLES = int(TARGET_RATE * FRAME_MS / 1000)  # 1600 samples = 3200 bytes
MAX_BUFFER_SAMPLES = TARGET_RATE * 2  # keep up to 2 seconds buffered

PcmFrameCallback = Callable[[bytes, int, int], None]


def list_audio_devices() -> dict[str, Any]:
    """Return available Windows microphones and WASAPI speaker loopback devices."""
    pa = None
    try:
        pa = pyaudio.PyAudio()
        try:
            wasapi_info = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
            wasapi_idx = int(wasapi_info["index"])
        except Exception:
            wasapi_idx = -1

        default_mic_idx: int | None = None
        try:
            default_mic_idx = int(pa.get_default_input_device_info()["index"])
        except Exception:
            pass

        default_loop_idx: int | None = None
        try:
            default_loop_idx = int(pa.get_default_wasapi_loopback()["index"])
        except Exception:
            pass

        mics_by_name: dict[str, dict[str, Any]] = {}
        for idx in range(pa.get_device_count()):
            info = pa.get_device_info_by_index(idx)
            if int(info.get("maxInputChannels", 0)) <= 0:
                continue
            if info.get("isLoopbackDevice"):
                continue
            name = str(info.get("name", f"Device {idx}")).strip()
            host_idx = int(info.get("hostApi", -1))
            is_wasapi = host_idx == wasapi_idx
            is_def = idx == default_mic_idx

            candidate = {
                "index": idx,
                "name": name,
                "rate": int(float(info.get("defaultSampleRate", 16000))),
                "channels": int(info.get("maxInputChannels", 1)),
                "is_wasapi": is_wasapi,
                "is_default": is_def,
            }
            existing = mics_by_name.get(name)
            if existing is None or (not existing["is_wasapi"] and is_wasapi) or is_def:
                if existing and existing["is_default"]:
                    candidate["is_default"] = True
                mics_by_name[name] = candidate

        microphones = sorted(
            mics_by_name.values(),
            key=lambda d: (not d["is_default"], not d["is_wasapi"], d["name"]),
        )
        if microphones and not any(d["is_default"] for d in microphones):
            microphones[0]["is_default"] = True

        loopbacks: list[dict[str, Any]] = []
        seen_loop_idx: set[int] = set()
        try:
            for info in pa.get_loopback_device_info_generator():
                idx = int(info["index"])
                if idx in seen_loop_idx:
                    continue
                seen_loop_idx.add(idx)
                loopbacks.append(
                    {
                        "index": idx,
                        "name": str(info.get("name", f"Loopback {idx}")).strip(),
                        "rate": int(float(info.get("defaultSampleRate", 48000))),
                        "channels": int(info.get("maxInputChannels", 2)),
                        "is_default": idx == default_loop_idx,
                    }
                )
        except Exception:
            pass

        loopbacks.sort(key=lambda d: (not d["is_default"], d["name"]))
        if loopbacks and not any(d["is_default"] for d in loopbacks):
            loopbacks[0]["is_default"] = True

        return {
            "available": True,
            "microphones": microphones,
            "loopbacks": loopbacks,
            "error": None,
        }
    except Exception as exc:
        return {
            "available": False,
            "microphones": [],
            "loopbacks": [],
            "error": str(exc),
        }
    finally:
        if pa is not None:
            try:
                pa.terminate()
            except Exception:
                pass


def _resample_to_16k_mono(pcm_bytes: bytes, src_rate: int, channels: int) -> np.ndarray:
    """Convert raw 16-bit PCM bytes into float32 mono array at 16kHz."""
    if not pcm_bytes:
        return np.empty(0, dtype=np.float32)
    samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) / 32768.0
    if channels > 1:
        usable = (len(samples) // channels) * channels
        if usable == 0:
            return np.empty(0, dtype=np.float32)
        mono = samples[:usable].reshape(-1, channels).mean(axis=1)
    else:
        mono = samples

    if src_rate > 0 and src_rate != TARGET_RATE and len(mono) > 0:
        target_len = max(1, int(round(len(mono) * TARGET_RATE / float(src_rate))))
        x_old = np.linspace(0.0, 1.0, len(mono), endpoint=False)
        x_new = np.linspace(0.0, 1.0, target_len, endpoint=False)
        mono = np.interp(x_new, x_old, mono).astype(np.float32)
    return mono


def _calc_level(arr: np.ndarray) -> int:
    if len(arr) == 0:
        return 0
    rms = float(np.sqrt(np.mean(arr * arr)))
    return max(0, min(100, int(round(rms * 420.0))))


class DualAudioCapture:
    """Captures mic and/or Windows WASAPI loopback via non-blocking callbacks and mixes 100ms frames."""

    def __init__(
        self,
        source_mode: str = "both",
        mic_index: int | None = None,
        loopback_index: int | None = None,
        on_pcm_frame: PcmFrameCallback | None = None,
    ) -> None:
        self.source_mode = source_mode if source_mode in {"both", "mic", "system"} else "both"
        self.mic_index = mic_index
        self.loopback_index = loopback_index
        self.on_pcm_frame = on_pcm_frame

        self._pa: pyaudio.PyAudio | None = None
        self._mic_stream: Any = None
        self._sys_stream: Any = None
        self._mic_buf: deque[float] = deque(maxlen=MAX_BUFFER_SAMPLES)
        self._sys_buf: deque[float] = deque(maxlen=MAX_BUFFER_SAMPLES)
        self._buf_lock = threading.Lock()
        self._mic_level = 0
        self._sys_level = 0
        self._mic_last_ts = 0.0
        self._sys_last_ts = 0.0
        self._stop_event = threading.Event()
        self._mixer_thread: threading.Thread | None = None

    def _resolve_device_info(self, pa: pyaudio.PyAudio, dev_index: int | None, is_loopback: bool) -> dict[str, Any]:
        if dev_index is not None:
            return pa.get_device_info_by_index(int(dev_index))
        if is_loopback:
            return pa.get_default_wasapi_loopback()
        return pa.get_default_input_device_info()

    def _open_stream(
        self,
        pa: pyaudio.PyAudio,
        dev_info: dict[str, Any],
        is_mic: bool,
    ) -> Any:
        channels = max(1, min(2, int(dev_info.get("maxInputChannels", 1))))
        rate = int(float(dev_info.get("defaultSampleRate", 16000)))
        frames_per_buffer = max(256, int(rate * 0.05))  # 50ms hardware callback chunks

        def _callback(in_data, _frame_count, _time_info, _status):
            if in_data and not self._stop_event.is_set():
                mono = _resample_to_16k_mono(in_data, rate, channels)
                if len(mono) > 0:
                    lvl = _calc_level(mono)
                    now = time.monotonic()
                    with self._buf_lock:
                        if is_mic:
                            self._mic_buf.extend(mono.tolist())
                            self._mic_level = max(lvl, int(self._mic_level * 0.5))
                            self._mic_last_ts = now
                        else:
                            self._sys_buf.extend(mono.tolist())
                            self._sys_level = max(lvl, int(self._sys_level * 0.5))
                            self._sys_last_ts = now
            return (None, pyaudio.paContinue)

        return pa.open(
            format=pyaudio.paInt16,
            channels=channels,
            rate=rate,
            input=True,
            input_device_index=int(dev_info["index"]),
            frames_per_buffer=frames_per_buffer,
            stream_callback=_callback,
        )

    def _pop_frame(self, buf: deque[float], n_samples: int) -> np.ndarray:
        count = min(n_samples, len(buf))
        if count == 0:
            return np.zeros(n_samples, dtype=np.float32)
        chunk = [buf.popleft() for _ in range(count)]
        arr = np.asarray(chunk, dtype=np.float32)
        if count < n_samples:
            padded = np.zeros(n_samples, dtype=np.float32)
            padded[:count] = arr
            return padded
        return arr

    def _mixer_loop(self) -> None:
        next_tick = time.monotonic()
        while not self._stop_event.is_set():
            next_tick += FRAME_MS / 1000.0
            sleep_for = next_tick - time.monotonic()
            if sleep_for > 0:
                if self._stop_event.wait(sleep_for):
                    break
            else:
                next_tick = time.monotonic()

            now = time.monotonic()
            with self._buf_lock:
                mic_arr = (
                    self._pop_frame(self._mic_buf, FRAME_SAMPLES)
                    if self._mic_stream is not None
                    else np.zeros(FRAME_SAMPLES, dtype=np.float32)
                )
                sys_arr = (
                    self._pop_frame(self._sys_buf, FRAME_SAMPLES)
                    if self._sys_stream is not None
                    else np.zeros(FRAME_SAMPLES, dtype=np.float32)
                )
                if now - self._mic_last_ts > 0.25:
                    self._mic_level = int(self._mic_level * 0.4)
                if now - self._sys_last_ts > 0.25:
                    self._sys_level = int(self._sys_level * 0.4)
                m_lvl = self._mic_level if self._mic_stream is not None else 0
                s_lvl = self._sys_level if self._sys_stream is not None else 0

            if self.source_mode == "both":
                mixed = np.clip((mic_arr + sys_arr) * 0.9, -1.0, 1.0)
            elif self.source_mode == "system":
                mixed = np.clip(sys_arr, -1.0, 1.0)
            else:
                mixed = np.clip(mic_arr, -1.0, 1.0)

            pcm_bytes = (mixed * 32767.0).astype(np.int16).tobytes()
            if self.on_pcm_frame is not None:
                self.on_pcm_frame(pcm_bytes, m_lvl, s_lvl)

    def start(self) -> None:
        """Open selected audio capture streams and start the 100ms mixer thread."""
        logger = get_logger()
        self._stop_event.clear()
        pa = pyaudio.PyAudio()
        self._pa = pa
        try:
            if self.source_mode in {"both", "mic"}:
                try:
                    mic_info = self._resolve_device_info(pa, self.mic_index, is_loopback=False)
                    self._mic_stream = self._open_stream(pa, mic_info, is_mic=True)
                    self._mic_stream.start_stream()
                    logger.info("ضبط زنده میکروفون فعال شد: %s", mic_info.get("name"))
                except Exception as exc:
                    if self.source_mode == "mic":
                        raise RuntimeError(f"میکروفون قابل باز کردن نبود: {exc}") from exc
                    logger.warning("میکروفون در دسترس نبود (%s)؛ ادامه فقط با صدای سیستم.", exc)

            if self.source_mode in {"both", "system"}:
                try:
                    loop_info = self._resolve_device_info(pa, self.loopback_index, is_loopback=True)
                    self._sys_stream = self._open_stream(pa, loop_info, is_mic=False)
                    self._sys_stream.start_stream()
                    logger.info("ضبط زنده صدای سیستم (WASAPI Loopback) فعال شد: %s", loop_info.get("name"))
                except Exception as exc:
                    if self.source_mode == "system" or self._mic_stream is None:
                        raise RuntimeError(f"صدای سیستم (WASAPI Loopback) قابل باز کردن نبود: {exc}") from exc
                    logger.warning("صدای سیستم در دسترس نبود (%s)؛ ادامه فقط با میکروفون.", exc)

            if self._mic_stream is None and self._sys_stream is None:
                raise RuntimeError("هیچ دستگاه صوتی فعالی برای ضبط زنده باز نشد.")

            self._mixer_thread = threading.Thread(target=self._mixer_loop, name="live-audio-mixer", daemon=True)
            self._mixer_thread.start()
        except Exception:
            self.stop()
            raise

    def stop(self) -> None:
        """Stop mixer thread, close audio streams, and terminate PyAudio."""
        self._stop_event.set()
        if self._mixer_thread is not None:
            self._mixer_thread.join(timeout=2.0)
            self._mixer_thread = None
        for stream in (self._mic_stream, self._sys_stream):
            if stream is not None:
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception:
                    pass
        self._mic_stream = None
        self._sys_stream = None
        if self._pa is not None:
            try:
                self._pa.terminate()
            except Exception:
                pass
            self._pa = None
