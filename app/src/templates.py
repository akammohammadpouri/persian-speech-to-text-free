"""Structured Persian output templates for meetings, interviews, lectures, and raw transcripts."""

from __future__ import annotations

from typing import Any

CLEANUP_RULES = (
    "- کلمات مکث و تپق‌های گفتاری مانند «اا»، «اِ»، «اوم»، «چیزه» و تکرارهای بی‌معنای وسط جمله را حذف کن، "
    "اما هیچ اطلاعات، عدد، اسم یا نکته واقعی را جا نینداز.\n"
    "- اصطلاحات انگلیسی و اسامی خاص را با املای صحیح بنویس."
)

TEMPLATES: dict[str, dict[str, Any]] = {
    "meeting_notes": {
        "key": "meeting_notes",
        "label": "صورت‌جلسه و مدیریت دانش (پیش‌فرض)",
        "include_transcript": True,
        "skip_synthesis": False,
        "sections_prompt": (
            "## خلاصه مدیریتی\n"
            "(۴ تا ۶ جمله شفاف درباره هدف، محورهای اصلی و نتیجه کلی جلسه)\n\n"
            "## تصمیم‌های گرفته‌شده\n"
            "(فهرست بولت‌دار تصمیم‌های قطعی؛ اگر تصمیمی گرفته نشده بنویس «تصمیم قطعی ثبت نشد»)\n\n"
            "## اقدامات و وظایف (Action Items)\n"
            "| اقدام | مسئول | زمان / اولویت |\n"
            "|---|---|---|\n"
            "(ردیف‌های جدول؛ اگر موردی نبود یک ردیف «موردی مطرح نشد | - | -» بگذار)\n\n"
            "## ایده‌ها، بینش‌ها و نکات کلیدی\n"
            "(نکات مهم، ریسک‌ها، پیشنهادها و بینش‌های ارزشمند گفتگو)\n\n"
            "## سوالات باز و موارد نیازمند پیگیری\n"
            "(موضوعاتی که بی‌پاسخ مانده یا نیاز به پیگیری بعدی دارد)"
        ),
    },
    "interview_content": {
        "key": "interview_content",
        "label": "مصاحبه و تولید محتوا (مقاله و FAQ)",
        "include_transcript": True,
        "skip_synthesis": False,
        "sections_prompt": (
            "## معرفی موضوع و مهمان\n"
            "(معرفی کوتاه مصاحبه‌شونده، زمینه گفتگو و هدف تولید محتوا)\n\n"
            "## نکات طلایی و نقل‌قول‌های دست‌اول\n"
            "(جملات شاخص، تجربه‌های واقعی، عدد و رقم‌ها و حقایق کلیدی گفته‌شده توسط مهمان)\n\n"
            "## پیشنهاد تیتر و ساختار مقاله (سئومحور)\n"
            "(پیشنهاد ۲ تا ۳ تیتر جذاب + سرفصل‌های پیشنهادی H2/H3 برای نگارش مقاله وب‌سایت)\n\n"
            "## سوالات متداول استخراج‌شده (FAQ)\n"
            "(۵ تا ۸ سوال و جواب کوتاه و کاربردی بر اساس گفتگو)\n\n"
            "## موارد نیازمند استعلام یا پیگیری\n"
            "(سوالات جامانده یا نکته‌هایی که پیش از انتشار باید بررسی/تایید شوند)"
        ),
    },
    "lecture_notes": {
        "key": "lecture_notes",
        "label": "جزوه آموزشی و خلاصه کلاس",
        "include_transcript": True,
        "skip_synthesis": False,
        "sections_prompt": (
            "## چکیده درس\n"
            "(مرور کلی موضوع جلسه آموزشی و هدف یادگیری)\n\n"
            "## مفاهیم و تعاریف کلیدی\n"
            "(تعریف شفاف اصطلاحات و مفاهیم اصلی مطرح‌شده)\n\n"
            "## ساختار موضوعی جزوه\n"
            "(تقسیم‌بندی منظم سرفصل‌های آموزش داده‌شده به صورت تیتر و زیرتیتر آموزشی)\n\n"
            "## مثال‌ها و نکات کاربردی\n"
            "(مثال‌های بیان‌شده، نکات کنکوری/امتحانی یا تجربه‌های عملی)\n\n"
            "## سوالات مرور و تمرین\n"
            "(چند سوال کلیدی برای مرور و تثبیت مطالب)"
        ),
    },
    "clean_transcript": {
        "key": "clean_transcript",
        "label": "متن کامل ویرایش‌شده (بدون خلاصه)",
        "include_transcript": True,
        "skip_synthesis": True,
        "sections_prompt": "",
    },
}


def get_template(key: str | None) -> dict[str, Any]:
    """Return template config by key, falling back to meeting_notes."""
    if key and key in TEMPLATES:
        return TEMPLATES[key]
    return TEMPLATES["meeting_notes"]


def list_templates() -> list[dict[str, str]]:
    """Return ordered list of templates for UI dropdowns."""
    return [{"key": v["key"], "label": v["label"]} for v in TEMPLATES.values()]
