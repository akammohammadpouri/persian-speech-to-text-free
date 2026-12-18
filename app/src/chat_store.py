"""Thread-safe persistent storage for Direct Chat history and custom uploaded attachments."""

from __future__ import annotations

import io
import json
import os
import re
import threading
import uuid
import xml.etree.ElementTree as ET
import zipfile
from datetime import datetime
from pathlib import Path
from typing import Any

from src.settings import CHAT_HISTORY_PATH, CHAT_UPLOADS_DIR, OUTPUT_DIR

MAX_SAVED_CHATS = 100
MAX_CUSTOM_FILES_PER_CHAT = 5
MAX_CUSTOM_FILE_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_DOCX_XML_MEMBER_BYTES = 25 * 1024 * 1024  # 25 MB per XML member
MAX_DOCX_TOTAL_XML_BYTES = 30 * 1024 * 1024  # 30 MB total extracted XML
MAX_EXTRACTED_TEXT_CHARS = 60_000

TEXT_CHAT_EXTENSIONS = {
    ".txt",
    ".md",
    ".csv",
    ".json",
    ".srt",
    ".vtt",
    ".log",
    ".html",
    ".xml",
}
DOCX_EXTENSION = ".docx"
PDF_EXTENSION = ".pdf"
ALLOWED_CHAT_FILE_EXTENSIONS = TEXT_CHAT_EXTENSIONS | {DOCX_EXTENSION, PDF_EXTENSION}

_CHAT_LOCK = threading.Lock()
_DEFAULT_TITLE = "چت جدید"
_WORD_NS = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


def _now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def _auto_title(text: str, max_len: int = 46) -> str:
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        return _DEFAULT_TITLE
    if len(cleaned) <= max_len:
        return cleaned
    return cleaned[: max_len - 1].rstrip() + "…"


def _sanitize_filename(raw_name: str | None) -> str:
    base = Path(raw_name or "file.txt").name
    cleaned = "".join(ch if ch not in '<>:"/\\|?*' else "_" for ch in base).strip()
    return cleaned or "file.txt"


def _decode_text_bytes(raw_bytes: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "cp1256", "latin-1"):
        try:
            return raw_bytes.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace")


def _extract_docx_text(raw_bytes: bytes) -> str:
    paragraphs: list[str] = []
    total_xml_bytes = 0
    try:
        with zipfile.ZipFile(io.BytesIO(raw_bytes)) as zf:
            xml_names = ["word/document.xml"] + [
                n
                for n in sorted(zf.namelist())
                if (n.startswith("word/header") or n.startswith("word/footer")) and n.endswith(".xml")
            ]
            for name in xml_names:
                if name not in zf.namelist():
                    continue
                info = zf.getinfo(name)
                if info.file_size > MAX_DOCX_XML_MEMBER_BYTES:
                    raise ValueError("حجم داخلی فایل Word بیش از حد مجاز است.")
                total_xml_bytes += info.file_size
                if total_xml_bytes > MAX_DOCX_TOTAL_XML_BYTES:
                    raise ValueError("حجم داخلی فایل Word بیش از حد مجاز است.")
                xml_bytes = zf.read(name)
                if len(xml_bytes) > MAX_DOCX_XML_MEMBER_BYTES:
                    raise ValueError("حجم داخلی فایل Word بیش از حد مجاز است.")
                root = ET.fromstring(xml_bytes)
                for para in root.iter(f"{_WORD_NS}p"):
                    parts: list[str] = []
                    for elem in para.iter():
                        if elem.tag == f"{_WORD_NS}t" and elem.text:
                            parts.append(elem.text)
                        elif elem.tag == f"{_WORD_NS}tab":
                            parts.append("\t")
                        elif elem.tag in {f"{_WORD_NS}br", f"{_WORD_NS}cr"}:
                            parts.append("\n")
                    line = "".join(parts).strip()
                    if line:
                        paragraphs.append(line)
    except (zipfile.BadZipFile, ET.ParseError, KeyError) as exc:
        raise ValueError(f"فایل Word (.docx) معتبر نیست یا خوانده نشد: {exc}") from exc
    return "\n\n".join(paragraphs).strip()


def _dedupe_note_names(names: list[str] | None) -> list[str]:
    result: list[str] = []
    seen: set[str] = set()
    for raw in names or []:
        name = str(raw or "").strip()
        if not name or Path(name).name != name or not name.lower().endswith(".md"):
            continue
        if name not in seen:
            seen.add(name)
            result.append(name)
    return result[:12]


def _load_store_unlocked() -> dict[str, Any]:
    if not CHAT_HISTORY_PATH.exists():
        return {"chats": []}
    try:
        data = json.loads(CHAT_HISTORY_PATH.read_text(encoding="utf-8"))
        if isinstance(data, dict) and isinstance(data.get("chats"), list):
            return data
    except (OSError, json.JSONDecodeError):
        pass
    return {"chats": []}


def _save_store_unlocked(store: dict[str, Any]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_path = CHAT_HISTORY_PATH.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(store, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_path, CHAT_HISTORY_PATH)


def _unlink_pdf_safe(stored_name: str | None) -> None:
    if not stored_name or Path(stored_name).name != stored_name:
        return
    try:
        target = (CHAT_UPLOADS_DIR / stored_name).resolve()
        if target.parent == CHAT_UPLOADS_DIR.resolve() and target.exists():
            target.unlink()
    except OSError:
        pass


def _find_chat_unlocked(store: dict[str, Any], chat_id: str) -> tuple[int, dict[str, Any] | None]:
    for idx, chat in enumerate(store.get("chats", [])):
        if chat.get("id") == chat_id:
            return idx, chat
    return -1, None


def _summarize_chat(chat: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": chat.get("id", ""),
        "title": chat.get("title") or _DEFAULT_TITLE,
        "created_at": chat.get("created_at") or "",
        "updated_at": chat.get("updated_at") or "",
        "message_count": len(chat.get("messages") or []),
        "note_count": len(chat.get("note_filenames") or []),
        "custom_file_count": len(chat.get("custom_files") or []),
        "model_pref": chat.get("model_pref") or "auto",
    }


def _sanitize_custom_file_meta(item: dict[str, Any]) -> dict[str, Any]:
    kind = item.get("kind") or "text"
    missing = False
    if kind == "pdf":
        stored_name = str(item.get("stored_name") or "")
        if not stored_name or Path(stored_name).name != stored_name:
            missing = True
        else:
            missing = not (CHAT_UPLOADS_DIR / stored_name).is_file()
    return {
        "id": item.get("id", ""),
        "filename": item.get("filename", ""),
        "kind": kind,
        "size_bytes": int(item.get("size_bytes") or 0),
        "char_count": int(item.get("char_count") or 0),
        "missing": missing,
    }


def _compute_missing_notes(note_filenames: list[str]) -> list[str]:
    missing: list[str] = []
    output_root = OUTPUT_DIR.resolve()
    for fname in note_filenames:
        if not fname or Path(fname).name != fname:
            missing.append(fname)
            continue
        candidate = (OUTPUT_DIR / fname).resolve()
        if candidate.parent != output_root or not candidate.is_file():
            missing.append(fname)
    return missing


def _serialize_chat_detail(chat: dict[str, Any]) -> dict[str, Any]:
    note_names = list(chat.get("note_filenames") or [])
    return {
        "id": chat.get("id", ""),
        "title": chat.get("title") or _DEFAULT_TITLE,
        "created_at": chat.get("created_at") or "",
        "updated_at": chat.get("updated_at") or "",
        "model_pref": chat.get("model_pref") or "auto",
        "note_filenames": note_names,
        "missing_notes": _compute_missing_notes(note_names),
        "custom_files": [_sanitize_custom_file_meta(f) for f in (chat.get("custom_files") or [])],
        "messages": [
            {
                "role": m.get("role", "user"),
                "content": m.get("content", ""),
                "model": m.get("model", ""),
                "ts": m.get("ts", ""),
            }
            for m in (chat.get("messages") or [])
        ],
    }


def list_chats() -> list[dict[str, Any]]:
    with _CHAT_LOCK:
        store = _load_store_unlocked()
        chats = sorted(
            store.get("chats", []),
            key=lambda c: str(c.get("updated_at") or c.get("created_at") or ""),
            reverse=True,
        )
        return [_summarize_chat(c) for c in chats]


def get_chat(chat_id: str) -> dict[str, Any] | None:
    with _CHAT_LOCK:
        store = _load_store_unlocked()
        _, chat = _find_chat_unlocked(store, chat_id)
        if chat is None:
            return None
        return _serialize_chat_detail(chat)


def get_chat_custom_files_for_llm(chat_id: str) -> list[dict[str, Any]]:
    with _CHAT_LOCK:
        store = _load_store_unlocked()
        _, chat = _find_chat_unlocked(store, chat_id)
        if chat is None:
            return []
        result: list[dict[str, Any]] = []
        uploads_root = CHAT_UPLOADS_DIR.resolve()
        for item in chat.get("custom_files") or []:
            kind = item.get("kind") or "text"
            if kind == "text":
                content = str(item.get("text_content") or "")
                if content.strip():
                    result.append(
                        {
                            "filename": item.get("filename", "attachment.txt"),
                            "kind": "text",
                            "content": content,
                        }
                    )
            elif kind == "pdf":
                stored_name = str(item.get("stored_name") or "")
                if not stored_name or Path(stored_name).name != stored_name:
                    continue
                target = (CHAT_UPLOADS_DIR / stored_name).resolve()
                if target.parent == uploads_root and target.is_file():
                    result.append(
                        {
                            "filename": item.get("filename", "document.pdf"),
                            "kind": "pdf",
                            "path": str(target),
                        }
                    )
        return result


def create_chat(
    title: str | None = None,
    note_filenames: list[str] | None = None,
    model_pref: str = "auto",
) -> dict[str, Any]:
    now = _now_iso()
    clean_title = (title or "").strip() or _DEFAULT_TITLE
    chat: dict[str, Any] = {
        "id": uuid.uuid4().hex[:12],
        "title": clean_title,
        "created_at": now,
        "updated_at": now,
        "model_pref": (model_pref or "auto").strip() or "auto",
        "note_filenames": _dedupe_note_names(note_filenames),
        "custom_files": [],
        "messages": [],
    }
    with _CHAT_LOCK:
        store = _load_store_unlocked()
        chats = list(store.get("chats", []))
        chats.insert(0, chat)
        if len(chats) > MAX_SAVED_CHATS:
            chats.sort(
                key=lambda c: str(c.get("updated_at") or c.get("created_at") or ""),
                reverse=True,
            )
            dropped = chats[MAX_SAVED_CHATS:]
            chats = chats[:MAX_SAVED_CHATS]
            for old_chat in dropped:
                for cf in old_chat.get("custom_files") or []:
                    if cf.get("kind") == "pdf":
                        _unlink_pdf_safe(cf.get("stored_name"))
        store["chats"] = chats
        _save_store_unlocked(store)
        return _serialize_chat_detail(chat)


def update_chat(
    chat_id: str,
    title: str | None = None,
    note_filenames: list[str] | None = None,
    model_pref: str | None = None,
) -> dict[str, Any] | None:
    with _CHAT_LOCK:
        store = _load_store_unlocked()
        _, chat = _find_chat_unlocked(store, chat_id)
        if chat is None:
            return None
        if title is not None:
            clean_title = title.strip()
            if clean_title:
                chat["title"] = clean_title[:80]
        if note_filenames is not None:
            chat["note_filenames"] = _dedupe_note_names(note_filenames)
        if model_pref is not None:
            chat["model_pref"] = model_pref.strip() or "auto"
        chat["updated_at"] = _now_iso()
        _save_store_unlocked(store)
        return _serialize_chat_detail(chat)


def append_exchange(
    chat_id: str,
    user_text: str,
    assistant_text: str,
    model_used: str,
    note_filenames: list[str] | None = None,
    model_pref: str | None = None,
) -> dict[str, Any] | None:
    now = _now_iso()
    with _CHAT_LOCK:
        store = _load_store_unlocked()
        _, chat = _find_chat_unlocked(store, chat_id)
        if chat is None:
            return None
        messages = chat.setdefault("messages", [])
        messages.append({"role": "user", "content": user_text, "model": "", "ts": now})
        messages.append(
            {"role": "assistant", "content": assistant_text, "model": model_used or "", "ts": now}
        )
        cur_title = str(chat.get("title") or "").strip()
        if not cur_title or cur_title == _DEFAULT_TITLE:
            chat["title"] = _auto_title(user_text)
        if note_filenames is not None:
            chat["note_filenames"] = _dedupe_note_names(note_filenames)
        if model_pref is not None:
            chat["model_pref"] = model_pref.strip() or "auto"
        chat["updated_at"] = now
        _save_store_unlocked(store)
        return _summarize_chat(chat)


def add_custom_file(chat_id: str, original_name: str, raw_bytes: bytes) -> dict[str, Any]:
    if len(raw_bytes) > MAX_CUSTOM_FILE_BYTES:
        raise ValueError("حجم فایل نباید بیشتر از ۱۰ مگابایت باشد.")
    safe_name = _sanitize_filename(original_name)
    ext = Path(safe_name).suffix.lower()
    if ext not in ALLOWED_CHAT_FILE_EXTENSIONS:
        allowed_str = "، ".join(sorted(ALLOWED_CHAT_FILE_EXTENSIONS))
        raise ValueError(f"فرمت {ext or 'نامشخص'} پشتیبانی نمی‌شود. فرمت‌های مجاز: {allowed_str}")

    safe_chat_id = re.sub(r"[^a-zA-Z0-9_-]", "", str(chat_id or ""))
    if not safe_chat_id:
        raise KeyError("گفتگو پیدا نشد.")

    file_id = uuid.uuid4().hex[:10]
    if ext == PDF_EXTENSION:
        if not raw_bytes.lstrip().startswith(b"%PDF-"):
            raise ValueError("فایل انتخاب‌شده یک سند PDF معتبر نیست.")
        record: dict[str, Any] = {
            "id": file_id,
            "filename": safe_name,
            "kind": "pdf",
            "size_bytes": len(raw_bytes),
            "char_count": 0,
            "stored_name": f"{safe_chat_id}_{file_id}.pdf",
        }
    else:
        if ext == DOCX_EXTENSION:
            text_content = _extract_docx_text(raw_bytes)
        else:
            text_content = _decode_text_bytes(raw_bytes).strip()
        if not text_content:
            raise ValueError("متن قابل خواندنی در این فایل پیدا نشد.")
        text_content = text_content[:MAX_EXTRACTED_TEXT_CHARS]
        record = {
            "id": file_id,
            "filename": safe_name,
            "kind": "text",
            "size_bytes": len(raw_bytes),
            "char_count": len(text_content),
            "text_content": text_content,
        }

    with _CHAT_LOCK:
        store = _load_store_unlocked()
        _, chat = _find_chat_unlocked(store, chat_id)
        if chat is None:
            raise KeyError("گفتگو پیدا نشد.")
        files = chat.setdefault("custom_files", [])
        if len(files) >= MAX_CUSTOM_FILES_PER_CHAT:
            raise ValueError(f"حداکثر {MAX_CUSTOM_FILES_PER_CHAT} فایل اختصاصی در هر گفتگو قابل پیوست است.")
        if record["kind"] == "pdf":
            CHAT_UPLOADS_DIR.mkdir(parents=True, exist_ok=True)
            uploads_root = CHAT_UPLOADS_DIR.resolve()
            target = (CHAT_UPLOADS_DIR / record["stored_name"]).resolve()
            if target.parent != uploads_root:
                raise ValueError("مسیر فایل نامعتبر است.")
            target.write_bytes(raw_bytes)
        files.append(record)
        chat["updated_at"] = _now_iso()
        _save_store_unlocked(store)
        return _sanitize_custom_file_meta(record)


def remove_custom_file(chat_id: str, file_id: str) -> bool:
    with _CHAT_LOCK:
        store = _load_store_unlocked()
        _, chat = _find_chat_unlocked(store, chat_id)
        if chat is None:
            return False
        files = chat.get("custom_files") or []
        kept: list[dict[str, Any]] = []
        removed = False
        for item in files:
            if item.get("id") == file_id:
                removed = True
                if item.get("kind") == "pdf":
                    _unlink_pdf_safe(item.get("stored_name"))
            else:
                kept.append(item)
        if not removed:
            return False
        chat["custom_files"] = kept
        chat["updated_at"] = _now_iso()
        _save_store_unlocked(store)
        return True


def delete_chat(chat_id: str) -> bool:
    with _CHAT_LOCK:
        store = _load_store_unlocked()
        idx, chat = _find_chat_unlocked(store, chat_id)
        if chat is None or idx < 0:
            return False
        for cf in chat.get("custom_files") or []:
            if cf.get("kind") == "pdf":
                _unlink_pdf_safe(cf.get("stored_name"))
        store["chats"].pop(idx)
        _save_store_unlocked(store)
        return True
