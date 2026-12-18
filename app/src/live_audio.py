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
        if src_rate > TARGET_RATE * 1.2 and len(mono) >= 5:
            kernel = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float32)
            mono = np.convolve(mono, kernel, mode="same").astype(np.float32)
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


def _soft_limit(arr: np.ndarray, threshold: float = 0.80, ceiling: float = 0.98) -> np.ndarray:
    """Apply smooth tanh soft-knee limiting above threshold without distorting quiet speech."""
    if len(arr) == 0:
        return arr
    headroom = max(1e-4, ceiling - threshold)
    mag = np.abs(arr)
    limited = np.where(
        mag > threshold,
        np.sign(arr) * (threshold + headroom * np.tanh((mag - threshold) / headroom)),
        arr,
    )
    return limited.astype(np.float32)


class _ChannelAGC:
    """Noise-floor-gated automatic gain control with smooth DC removal and soft limiting."""

    def __init__(
        self,
        target_rms: float = 0.10,
        speech_rms_floor: float = 0.0018,
        min_gain: float = 1.0,
        max_gain: float = 12.0,
        idle_gain: float = 2.5,
        attack: float = 0.55,
        release: float = 0.25,
        idle_decay: float = 0.03,
    ) -> None:
        self.target_rms = target_rms
        self.speech_rms_floor = speech_rms_floor
        self.min_gain = min_gain
        self.max_gain = max_gain
        self.idle_gain = idle_gain
        self.attack = attack
        self.release = release
        self.idle_decay = idle_decay
        self._dc = 0.0
        self._noise_floor = speech_rms_floor
        self.gain = idle_gain

    def reset(self) -> None:
        """Reset tracked DC offset, adaptive noise floor, and gain back to idle baseline."""
        self._dc = 0.0
        self._noise_floor = self.speech_rms_floor
        self.gain = self.idle_gain

    def process(self, arr: np.ndarray) -> np.ndarray:
        """Remove DC offset, adapt gain using an adaptive noise floor, and soft-limit peaks."""
        if len(arr) == 0:
            return arr
        self._dc = 0.95 * self._dc + 0.05 * float(np.mean(arr))
        centered = arr - np.float32(self._dc)
        rms = float(np.sqrt(np.mean(centered * centered)))
        if rms < self._noise_floor:
            self._noise_floor = max(0.0005, 0.85 * self._noise_floor + 0.15 * rms)
        elif rms < max(self._noise_floor * 4.0, 0.012):
            self._noise_floor = min(0.025, 0.96 * self._noise_floor + 0.04 * rms)
        active_thresh = max(self.speech_rms_floor, self._noise_floor * 1.8)
        if rms >= active_thresh:
            desired = min(self.max_gain, max(self.min_gain, self.target_rms / rms))
            alpha = self.attack if desired < self.gain else self.release
            self.gain += (desired - self.gain) * alpha
        else:
            idle_target = min(self.idle_gain, max(1.0, 0.015 / max(self._noise_floor, 0.001)))
            self.gain += (idle_target - self.gain) * self.idle_decay
        return _soft_limit(centered * np.float32(self.gain))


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
        self._mic_agc = _ChannelAGC(
            target_rms=0.10,
            speech_rms_floor=0.0018,
            min_gain=1.0,
            max_gain=12.0,
            idle_gain=2.5,
        )
        self._sys_agc = _ChannelAGC(
            target_rms=0.10,
            speech_rms_floor=0.0018,
            min_gain=1.0,
            max_gain=4.0,
            idle_gain=1.0,
        )
        self._stop_event = threading.Event()
        self._mixer_thread: threading.Thread | None = None

    def _resolve_device_info(self, pa: pyaudio.PyAudio, dev_index: int | None, is_loopback: bool) -> dict[str, Any]:
        if dev_index is not None:
            info = pa.get_device_info_by_index(int(dev_index))
            if not is_loopback or info.get("isLoopbackDevice"):
                return info
            get_logger().warning(
                "دستگاه انتخاب‌شده (%s) خروجی Loopback نیست؛ استفاده از خروجی پیش‌فرض سیستم...",
                info.get("name", dev_index),
            )
        if is_loopback:
            try:
                return pa.get_default_wasapi_loopback()
            except Exception:
                for info in pa.get_loopback_device_info_generator():
                    return info
                raise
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
                    now = time.monotonic()
                    with self._buf_lock:
                        if is_mic:
                            self._mic_buf.extend(mono.tolist())
                            self._mic_last_ts = now
                        else:
                            self._sys_buf.extend(mono.tolist())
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
                has_mic = self._mic_stream is not None
                has_sys = self._sys_stream is not None
                mic_arr = (
                    self._pop_frame(self._mic_buf, FRAME_SAMPLES)
                    if has_mic
                    else np.zeros(FRAME_SAMPLES, dtype=np.float32)
                )
                sys_arr = (
                    self._pop_frame(self._sys_buf, FRAME_SAMPLES)
                    if has_sys
                    else np.zeros(FRAME_SAMPLES, dtype=np.float32)
                )
                mic_active = has_mic and (now - self._mic_last_ts <= 0.25)
                sys_active = has_sys and (now - self._sys_last_ts <= 0.25)

            mic_proc = self._mic_agc.process(mic_arr) if has_mic else mic_arr
            sys_proc = self._sys_agc.process(sys_arr) if has_sys else sys_arr

            if has_mic:
                raw_m = _calc_level(mic_proc) if mic_active else 0
                self._mic_level = max(raw_m, int(self._mic_level * 0.4))
                m_lvl = self._mic_level
            else:
                self._mic_level = 0
                m_lvl = 0

            if has_sys:
                raw_s = _calc_level(sys_proc) if sys_active else 0
                self._sys_level = max(raw_s, int(self._sys_level * 0.4))
                s_lvl = self._sys_level
            else:
                self._sys_level = 0
                s_lvl = 0

            if self.source_mode == "both":
                mixed = _soft_limit(mic_proc + sys_proc)
            elif self.source_mode == "system":
                mixed = np.clip(sys_proc, -1.0, 1.0)
            else:
                mixed = np.clip(mic_proc, -1.0, 1.0)

            pcm_bytes = (mixed * 32767.0).astype(np.int16).tobytes()
            if self.on_pcm_frame is not None:
                self.on_pcm_frame(pcm_bytes, m_lvl, s_lvl)

    def start(self) -> None:
        """Open selected audio capture streams and start the 100ms mixer thread."""
        logger = get_logger()
        self._stop_event.clear()
        self._mic_agc.reset()
        self._sys_agc.reset()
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
