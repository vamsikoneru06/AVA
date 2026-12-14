"""Small, dependency-free parser for everyday time phrases.

parse_duration("1h 30m")                  -> 5400
parse_when("call mom at 6pm tomorrow")    -> (datetime, "call mom")
"""
import re
from datetime import datetime, timedelta, date

_UNIT_SECONDS = {"s": 1, "m": 60, "h": 3600, "d": 86400}
_UNIT = r"(seconds?|secs?|s|minutes?|mins?|m|hours?|hrs?|h|days?|d)"
_DUR_RE = re.compile(r"(\d+(?:\.\d+)?|an?|half an?)\s*" + _UNIT + r"\b", re.I)
_MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]
_WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_PARTS_OF_DAY = {"morning": 9, "noon": 12, "afternoon": 15, "evening": 18, "tonight": 20, "night": 20, "midnight": 0}


def parse_duration(text: str):
    """Total seconds in phrases like '25 minutes', '1h 30m', 'an hour', 'half an hour'."""
    total = 0.0
    for num, unit in _DUR_RE.findall(text or ""):
        num = num.lower()
        value = 0.5 if num.startswith("half") else 1.0 if num in ("a", "an") else float(num)
        total += value * _UNIT_SECONDS[unit[0].lower()]
    return int(total) if total > 0 else None


def _cut(text: str, m) -> str:
    return text[: m.start()] + " " + text[m.end():]


def _clean(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip(" ,.")
    return re.sub(r"\b(on|at|by|for|in)$", "", text).strip(" ,.")


def parse_when(text: str, now: datetime = None):
    """Return (datetime or None, text with the time phrase removed)."""
    now = now or datetime.now()
    s = f" {text} "

    rel = re.search(r"\bin\s+((?:(?:\d+(?:\.\d+)?|an?|half an?)\s*" + _UNIT + r"\b\s*(?:and\s+)?)+)", s, re.I)
    if rel:
        secs = parse_duration(rel.group(1))
        if secs:
            return now + timedelta(seconds=secs), _clean(_cut(s, rel))

    day, hour, minute, explicit_day, bare_hour = None, None, 0, False, False

    m = re.search(r"\b(tomorrow|tmrw|today|tonight)\b", s, re.I)
    if m:
        word = m.group(1).lower()
        day = now.date() + timedelta(days=1 if word in ("tomorrow", "tmrw") else 0)
        explicit_day = True
        if word == "tonight":
            hour = 20
        s = _cut(s, m)

    m = re.search(r"\b(?:on\s+|next\s+|this\s+)?(" + "|".join(_WEEKDAYS) + r")\b", s, re.I)
    if m and day is None:
        ahead = (_WEEKDAYS.index(m.group(1).lower()) - now.weekday()) % 7 or 7
        day, explicit_day = now.date() + timedelta(days=ahead), True
        s = _cut(s, m)

    m = re.search(r"\b(?:on\s+)?(\d{4})-(\d{1,2})-(\d{1,2})\b", s)
    if m and day is None:
        day, explicit_day = date(int(m.group(1)), int(m.group(2)), int(m.group(3))), True
        s = _cut(s, m)

    mon = "(" + "|".join(_MONTHS) + r")[a-z]*\.?"
    m = re.search(r"\b(?:on\s+)?" + mon + r"\s+(\d{1,2})(?:st|nd|rd|th)?\b", s, re.I) or re.search(
        r"\b(?:on\s+)?(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?" + mon, s, re.I
    )
    if m and day is None:
        a, b = m.group(1), m.group(2)
        month_word, dom = (a, b) if not a.isdigit() else (b, a)
        cand = date(now.year, _MONTHS.index(month_word[:3].lower()) + 1, int(dom))
        day, explicit_day = (cand if cand >= now.date() else cand.replace(year=now.year + 1)), True
        s = _cut(s, m)

    m = re.search(r"\b(?:at\s+|@\s*)?(\d{1,2})(?::(\d{2}))?\s*(a\.?m\.?|p\.?m\.?)(?=\W)", s, re.I)
    if m:
        hour, minute = int(m.group(1)) % 12, int(m.group(2) or 0)
        if m.group(3).lower().startswith("p"):
            hour += 12
        s = _cut(s, m)
    else:
        m = re.search(r"\b(?:at\s+)?([01]?\d|2[0-3]):([0-5]\d)\b", s) or re.search(r"\bat\s+(\d{1,2})\b(?!:)", s)
        if m:
            hour = int(m.group(1))
            minute = int(m.group(2)) if m.lastindex and m.lastindex >= 2 else 0
            bare_hour = ":" not in m.group(0)
            if bare_hour and 1 <= hour <= 7:
                hour += 12  # "at 6" almost always means 6 pm
            s = _cut(s, m)

    if hour is None:
        m = re.search(r"\b(?:this\s+|in\s+the\s+|at\s+)?(" + "|".join(_PARTS_OF_DAY) + r")\b", s, re.I)
        if m:
            hour = _PARTS_OF_DAY[m.group(1).lower()]
            s = _cut(s, m)

    if day is None and hour is None:
        return None, _clean(text)

    if hour is None:
        hour, minute = 9, 0
    when = datetime.combine(day or now.date(), datetime.min.time()).replace(hour=hour, minute=minute)
    if not explicit_day and when <= now:
        when += timedelta(days=1)
    return when, _clean(s)


def humanize(when: datetime, now: datetime = None) -> str:
    now = now or datetime.now()
    days = (when.date() - now.date()).days
    clock = when.strftime("%I:%M %p").lstrip("0")
    if days == 0:
        return f"today {clock}"
    if days == 1:
        return f"tomorrow {clock}"
    if days == -1:
        return f"yesterday {clock}"
    if 1 < days < 7:
        return f"{when.strftime('%A')} {clock}"
    return f"{when.strftime('%a %d %b %Y')} {clock}"
