"""Audio inspection, format normalization, and silence-aware chunking utilities."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any

import imageio_ffmpeg

from src.logging_setup import get_logger

MIME_BY_EXT = {
    ".mp3": "audio/mp3",
    ".wav": "audio/wav",
    ".ogg": "audio/ogg",
    ".flac": "audio/flac",
    ".aac": "audio/aac",
    ".aiff": "audio/aiff",
}

DIRECT_COMPATIBLE_EXTS = set(MIME_BY_EXT.keys())
UNCOMPRESSED_EXTS = {".wav", ".flac", ".aiff"}
MAX_DIRECT_BYTES = 25 * 1024 * 1024
MAX_UNCOMPRESSED_BYTES = 5 * 1024 * 1024
QUIET_AUDIO_THRESHOLD_DB = -25.0
AUDIO_NORM_FILTER = "highpass=f=80,dynaudnorm=f=150:g=15:p=0.9"

_DURATION_RE = re.compile(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)")
_MEAN_VOL_RE = re.compile(r"mean_volume:\s*(-?\d+(?:\.\d+)?)\s*dB")
_SILENCE_START_RE = re.compile(r"silence_start:\s*([0-9]+(?:\.[0-9]+)?)")
_SILENCE_END_RE = re.compile(r"silence_end:\s*([0-9]+(?:\.[0-9]+)?)")


def _get_ffmpeg() -> str:
    """Return path to bundled ffmpeg executable."""
    return imageio_ffmpeg.get_ffmpeg_exe()


def _run_ffmpeg(args: list[str]) -> subprocess.CompletedProcess[str]:
    """Run ffmpeg command capturing UTF-8 stderr/stdout without shell."""
    cmd = [_get_ffmpeg(), "-hide_banner", *args]
    return subprocess.run(
        cmd,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )


def get_audio_duration(file_path: Path) -> float:
    """Return media duration in seconds using ffmpeg probe."""
    if not file_path.exists():
        raise FileNotFoundError(f"فایل پیدا نشد: {file_path}")
    proc = _run_ffmpeg(["-i", str(file_path)])
    match = _DURATION_RE.search(proc.stderr or "")
    if not match:
        raise RuntimeError(
            f"امکان خواندن مدت‌زمان فایل صوتی وجود ندارد: {file_path.name}"
        )
    hours, minutes, seconds = match.groups()
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def format_duration(seconds: float) -> str:
    """Format seconds as HH:MM:SS or MM:SS."""
    total = max(0, int(round(seconds)))
    hrs, rem = divmod(total, 3600)
    mins, secs = divmod(rem, 60)
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def measure_mean_volume_db(audio_path: Path) -> float | None:
    """Measure average loudness in dBFS via ffmpeg volumedetect, returning None if unavailable."""
    proc = _run_ffmpeg(
        [
            "-i",
            str(audio_path),
            "-af",
            "volumedetect",
            "-f",
            "null",
            "-",
        ]
    )
    match = _MEAN_VOL_RE.search(proc.stderr or "")
    if not match:
        return None
    try:
        return float(match.group(1))
    except ValueError:
        return None


def prepare_audio_for_api(input_path: Path, work_dir: Path) -> tuple[Path, str, float]:
    """Prepare audio for Gemini API upload, normalizing quiet files and converting large/video files."""
    logger = get_logger()
    work_dir.mkdir(parents=True, exist_ok=True)
    duration = get_audio_duration(input_path)
    ext = input_path.suffix.lower()
    size_bytes = input_path.stat().st_size
    orig_mb = size_bytes / (1024 * 1024)
    mean_db = measure_mean_volume_db(input_path)

    vol_note = f" | میانگین صدا: {mean_db:.1f} dB" if mean_db is not None else ""
    logger.info(
        "بررسی فایل ورودی: %s | مدت: %s (%.1f ثانیه) | حجم: %.2f MB%s",
        input_path.name,
        format_duration(duration),
        duration,
        orig_mb,
        vol_note,
    )

    needs_norm = mean_db is not None and mean_db < QUIET_AUDIO_THRESHOLD_DB
    needs_uncompressed_compress = ext in UNCOMPRESSED_EXTS and size_bytes > MAX_UNCOMPRESSED_BYTES
    if (
        ext in DIRECT_COMPATIBLE_EXTS
        and size_bytes <= MAX_DIRECT_BYTES
        and not needs_uncompressed_compress
        and not needs_norm
    ):
        return input_path, MIME_BY_EXT[ext], duration

    prepared_path = work_dir / "prepared.mp3"
    if needs_norm:
        logger.info(
            "صدای فایل ضعیف است (%.1f dB < %.1f dB)؛ در حال تقویت داینامیک و تبدیل به MP3 مونو 16kHz (48kbps)...",
            mean_db,
            QUIET_AUDIO_THRESHOLD_DB,
        )
    else:
        logger.info("در حال تبدیل و بهینه‌سازی فایل به MP3 مونو 16kHz (48kbps)...")

    ff_args = ["-y", "-i", str(input_path), "-vn"]
    if needs_norm:
        ff_args.extend(["-af", AUDIO_NORM_FILTER])
    ff_args.extend(["-ac", "1", "-ar", "16000", "-b:a", "48k", str(prepared_path)])

    proc = _run_ffmpeg(ff_args)
    if proc.returncode != 0 or not prepared_path.exists():
        raise RuntimeError(
            f"خطا در تبدیل فرمت فایل {input_path.name}: {(proc.stderr or '')[-400:]}"
        )
    prep_mb = prepared_path.stat().st_size / (1024 * 1024)
    logger.info("فایل بهینه‌سازی شد: %.2f MB -> %.2f MB", orig_mb, prep_mb)
    return prepared_path, "audio/mp3", duration


def detect_silences(
    audio_path: Path,
    noise_db: str = "-35dB",
    min_silence_sec: float = 0.45,
) -> list[tuple[float, float]]:
    """Detect silent intervals [(start_sec, end_sec), ...] via ffmpeg silencedetect."""
    proc = _run_ffmpeg(
        [
            "-i",
            str(audio_path),
            "-af",
            f"silencedetect=noise={noise_db}:d={min_silence_sec}",
            "-f",
            "null",
            "-",
        ]
    )
    silences: list[tuple[float, float]] = []
    pending_start: float | None = None
    for line in (proc.stderr or "").splitlines():
        start_m = _SILENCE_START_RE.search(line)
        if start_m:
            pending_start = float(start_m.group(1))
            continue
        end_m = _SILENCE_END_RE.search(line)
        if end_m and pending_start is not None:
            end_val = float(end_m.group(1))
            if end_val > pending_start:
                silences.append((pending_start, end_val))
            pending_start = None
    return silences


def _pick_best_split_point(
    silences: list[tuple[float, float]],
    window_start: float,
    window_end: float,
) -> float:
    """Pick midpoint of the longest silence interval inside [window_start, window_end]."""
    best_mid: float | None = None
    best_len = -1.0
    for start, end in silences:
        mid = (start + end) / 2.0
        if window_start <= mid <= window_end:
            length = end - start
            if length > best_len:
                best_len = length
                best_mid = mid
    return best_mid if best_mid is not None else window_end


def split_audio_on_silence(
    audio_path: Path,
    work_dir: Path,
    max_chunk_sec: float | int = 780,
    search_window_sec: float | int = 150,
    overlap_sec: float | int = 15,
) -> list[dict[str, Any]]:
    """Split audio into chunks under max_chunk_sec at natural silence boundaries with overlap."""
    logger = get_logger()
    work_dir.mkdir(parents=True, exist_ok=True)
    duration = get_audio_duration(audio_path)

    if duration <= max_chunk_sec:
        return [
            {
                "path": audio_path,
                "mime_type": MIME_BY_EXT.get(audio_path.suffix.lower(), "audio/mp3"),
                "start": 0.0,
                "end": duration,
                "index": 1,
                "has_overlap": False,
            }
        ]

    silences = detect_silences(audio_path)
    logger.info("تعداد نقاط سکوت شناسایی‌شده برای برش طبیعی: %d", len(silences))

    chunks: list[dict[str, Any]] = []
    cursor = 0.0
    idx = 1

    while cursor < duration - 0.25:
        if duration - cursor <= max_chunk_sec:
            cut_end = duration
        else:
            window_end = cursor + float(max_chunk_sec)
            min_safe_start = cursor + min(60.0, float(max_chunk_sec) * 0.4)
            window_start = max(min_safe_start, window_end - float(search_window_sec))
            cut_end = _pick_best_split_point(silences, window_start, window_end)
            if cut_end <= cursor + 1.0:
                cut_end = min(duration, window_end)

        export_start = max(0.0, cursor - float(overlap_sec)) if idx > 1 and overlap_sec > 0 else cursor
        clip_duration = max(0.1, cut_end - export_start)
        chunk_path = work_dir / f"chunk_{idx:02d}.mp3"

        proc = _run_ffmpeg(
            [
                "-y",
                "-ss",
                f"{export_start:.3f}",
                "-t",
                f"{clip_duration:.3f}",
                "-i",
                str(audio_path),
                "-vn",
                "-ac",
                "1",
                "-ar",
                "16000",
                "-b:a",
                "48k",
                str(chunk_path),
            ]
        )
        if proc.returncode != 0 or not chunk_path.exists():
            raise RuntimeError(
                f"خطا در برش قطعه {idx} فایل صوتی: {(proc.stderr or '')[-400:]}"
            )

        logger.info(
            "قطعه %02d ساخته شد: %s تا %s (مدت %.1f ثانیه%s)",
            idx,
            format_duration(export_start),
            format_duration(cut_end),
            clip_duration,
            "، با هم‌پوشانی" if idx > 1 and overlap_sec > 0 else "",
        )

        chunks.append(
            {
                "path": chunk_path,
                "mime_type": "audio/mp3",
                "start": export_start,
                "end": cut_end,
                "index": idx,
                "has_overlap": idx > 1 and overlap_sec > 0,
            }
        )

        if cut_end >= duration - 0.1:
            break
        cursor = cut_end
        idx += 1

    return chunks
