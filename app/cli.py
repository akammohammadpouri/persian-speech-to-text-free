"""Command-line entrypoint for API check, folder scan, watcher, and local web UI."""

from __future__ import annotations

import argparse
import sys
import threading
import time
import webbrowser
from pathlib import Path

APP_DIR = Path(__file__).resolve().parent
if str(APP_DIR) not in sys.path:
    sys.path.insert(0, str(APP_DIR))

import uvicorn

import check_api
from src.gemini_pipeline import process_audio_file
from src.logging_setup import setup_logging
from src.settings import ensure_directories, load_config
from src.watcher import SmartFolderWatcher, scan_unprocessed_files

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def cmd_check() -> int:
    return check_api.main()


def cmd_process(target: str | None) -> int:
    setup_logging()
    ensure_directories()
    if target:
        files = [Path(target)]
    else:
        files = scan_unprocessed_files()
        if not files:
            print("فایل پردازش‌نشده‌ای در پوشه input_audio پیدا نشد.")
            return 0

    failures = 0
    for fpath in files:
        print(f"\n==> پردازش فایل: {fpath.name}")
        try:
            res = process_audio_file(
                fpath,
                progress_cb=lambda info: print(
                    f"  [{info.get('percent', 0):3d}%] [{info.get('stage')}] {info.get('message')}"
                ),
            )
            print(f"[OK] ذخیره شد در: {res['output_path']}")
        except Exception as exc:
            failures += 1
            print(f"[FAIL] خطا در پردازش {fpath.name}: {exc}")

    return 1 if failures else 0


def cmd_watch() -> int:
    setup_logging()
    ensure_directories()

    def _on_update(job: dict) -> None:
        print(f"[{job.get('status')}] [{job.get('percent', 0):3d}%] {job.get('filename')}: {job.get('message')}")

    watcher = SmartFolderWatcher(on_job_update=_on_update, scan_existing_on_start=True)
    watcher.start()
    print("پوشه هوشمند input_audio فعال شد. برای توقف Ctrl+C بزنید.")
    try:
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nدر حال توقف...")
        watcher.stop()
    return 0


def cmd_web(port: int, no_browser: bool) -> int:
    setup_logging()
    ensure_directories()
    url = f"http://127.0.0.1:{port}"
    print(f"در حال اجرای رابط وب لوکال روی {url} ...")
    if not no_browser:
        threading.Timer(1.5, lambda: webbrowser.open(url)).start()
    uvicorn.run(
        "src.web_app:app",
        host="127.0.0.1",
        port=port,
        log_level="info",
        app_dir=str(APP_DIR),
    )
    return 0


def main() -> int:
    cfg = load_config()
    parser = argparse.ArgumentParser(description="دستیار تبدیل صوت جلسه به متن و یادداشت با Gemini API")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("check", help="بررسی کلید API و مدل‌های در دسترس")

    p_proc = sub.add_parser("process", help="پردازش یک فایل یا کل فایل‌های جدید input_audio")
    p_proc.add_argument("path", nargs="?", default=None, help="مسیر فایل صوتی (اختیاری)")

    sub.add_parser("watch", help="پایش زنده و خودکار پوشه input_audio")

    p_web = sub.add_parser("web", help="اجرای رابط وب لوکال و پوشه هوشمند")
    p_web.add_argument("--port", type=int, default=int(cfg.get("port", 8765)))
    p_web.add_argument("--no-browser", action="store_true", help="مرورگر خودکار باز نشود")

    args = parser.parse_args()
    if args.command == "check":
        return cmd_check()
    if args.command == "process":
        return cmd_process(args.path)
    if args.command == "watch":
        return cmd_watch()
    if args.command == "web":
        return cmd_web(args.port, args.no_browser)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
