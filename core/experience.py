"""Experience from date ranges, and the second round look at each skill."""

import math
import re
from datetime import date

from core.screening import (
    INSTRUCTION,
    NEGATIVE,
    PROJECT,
    UNCERTAIN,
    mentions,
    normalize,
    sentences_of,
)

MONTHS = "jan feb mar apr may jun jul aug sep oct nov dec".split()
NAME = r"(?:(?:%s)[a-z]*\.?\s+|\d{1,2}/)?" % "|".join(MONTHS)
DATE = rf"(?<![\d/])({NAME})((?:19|20)\d\d)"
RANGE = re.compile(
    rf"{DATE}\s*(?:-|–|—|\bto\b|\buntil\b)\s*(?:{DATE}|(present|current|now)\b)",
    re.IGNORECASE,
)
SECTION = re.compile(
    r"^(skills|technical skills|education|certifications|summary|projects|"
    r"(?:professional |work |relevant )?experience|work history)\s*(?::|$)",
    re.IGNORECASE,
)
STUDY = re.compile(
    r"\b(university|college|school|degree|bsc|msc|bachelor|master of|diploma|studied)\b",
    re.IGNORECASE,
)


def month_number(prefix):
    prefix = prefix.strip().lower()
    if prefix.endswith("/"):
        return int(prefix[:-1])
    return MONTHS.index(prefix[:3]) + 1 if prefix else None


def period(match):
    """Return (first month, month after the last, still open) as month counts."""
    today = date.today()
    now = today.year * 12 + today.month
    start = int(match[2]) * 12 + (month_number(match[1]) or 1) - 1
    if match[5]:
        return start, now, True
    month = month_number(match[3])
    # "2018 - 2024" counts six years, "Jan 2018 - Dec 2024" counts seven.
    end = int(match[4]) * 12 + (month or 0)
    return start, min(end, now), False


def is_date_line(line):
    return bool(RANGE.search(line)) and not re.search(
        "[a-z]", RANGE.sub("", line), re.IGNORECASE
    )


def roles(text):
    """Split a resume into dated roles. Education dates are not work experience."""
    lines = [line.strip() for line in text.splitlines()]
    found, section = [], ""
    for i, line in enumerate(lines):
        heading = SECTION.match(line)
        if heading:
            section = heading[1].lower()
        match = RANGE.search(line)
        if not match or section in ("education", "certifications"):
            continue
        block = [line]
        if is_date_line(line) and i and lines[i - 1]:
            block.insert(0, lines[i - 1])
        for j in range(i + 1, len(lines)):
            title_of_next = j + 1 < len(lines) and is_date_line(lines[j + 1])
            if (
                not lines[j]
                or SECTION.match(lines[j])
                or RANGE.search(lines[j])
                or title_of_next
            ):
                break
            block.append(lines[j])
        if STUDY.search(" ".join(block[:2])):
            continue
        start, end, current = period(match)
        if end > start:
            found.append(
                {
                    "start": start,
                    "end": end,
                    "current": current,
                    "line": line,
                    "text": "\n".join(block),
                }
            )
    return found


def affirmed(text):
    return [
        line
        for line in sentences_of(text)
        if not (
            NEGATIVE.search(line)
            or INSTRUCTION.search(line)
            or UNCERTAIN.search(line)
        )
    ]


def tied(role, skill):
    return any(mentions(normalize(line), skill) for line in affirmed(role["text"]))


def total_years(items):
    """Add up periods, counting overlapping months once. Rounds down."""
    months, covered = 0, 0
    for start, end in sorted((r["start"], r["end"]) for r in items):
        months += max(0, end - max(start, covered))
        covered = max(covered, end)
    return math.floor(months / 12 * 10) / 10


def dated_experience(text, required):
    """Return (years, date line). Only roles that name a required skill count."""
    found = roles(text)
    groups = (
        [[r for r in found if tied(r, skill)] for skill in required]
        if required
        else [found]
    )
    best = max(groups, key=total_years, default=[])
    return (total_years(best), best[0]["line"]) if best else (None, None)


def assess(text, skills):
    """Second round: how deep and how recent is the evidence for each skill."""
    found = roles(text)
    lines = affirmed(text)
    depth = {}
    for skill in skills:
        hits = [line for line in lines if mentions(normalize(line), skill)]
        used = [r for r in found if tied(r, skill)]
        projects = sum(bool(PROJECT.search(line)) for line in hits)
        years = total_years(used) if used else None
        if projects >= 2 or (years or 0) >= 3:
            level = "strong"
        else:
            level = "demonstrated" if projects or used else "listed only"
        last = None
        if used:
            latest = max(used, key=lambda r: r["end"])
            last = "current" if latest["current"] else str((latest["end"] - 1) // 12)
        depth[skill] = {
            "level": level,
            "mentions": len(hits),
            "projects": projects,
            "years": years,
            "last_used": last,
        }
    return depth
