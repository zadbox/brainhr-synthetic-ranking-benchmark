"""Chronology flags, kept on the extraction record.

Flags never exclude a candidate and never change a score. Career gaps can correlate with
caregiving, illness or parental leave, so a reviewer could only ever see them as neutral
questions. No view shows them yet: that choice is open (DD8), so no human review of them
can be claimed. No age-based rule exists: the manuscript's "before age 16" check would need a
birth date or an inference from it, which is a protected attribute with no job-related use.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

_MONTHS = {
    "janvier": 1, "janv": 1, "january": 1, "jan": 1,
    "fevrier": 2, "février": 2, "fevr": 2, "févr": 2, "february": 2, "feb": 2,
    "mars": 3, "march": 3, "mar": 3,
    "avril": 4, "avr": 4, "april": 4, "apr": 4,
    "mai": 5, "may": 5,
    "juin": 6, "june": 6, "jun": 6,
    "juillet": 7, "juil": 7, "july": 7, "jul": 7,
    "aout": 8, "août": 8, "august": 8, "aug": 8,
    "septembre": 9, "sept": 9, "september": 9, "sep": 9,
    "octobre": 10, "october": 10, "oct": 10,
    "novembre": 11, "november": 11, "nov": 11,
    "decembre": 12, "décembre": 12, "december": 12, "dec": 12, "déc": 12,
}
_CURRENT = {"present", "présent", "aujourd'hui", "aujourd’hui", "en cours", "current", "now", "actuel"}
_CONCURRENT_OK = ("freelance", "indépendant", "independant", "consult", "temps partiel", "part-time", "part time",
                  "entrepreneur", "fondateur", "founder", "auto-entrepreneur", "bénévol", "volunteer", "stage",
                  "intern", "alternance", "vacataire", "enseignant vacataire")
GAP_MONTHS = 6
OVERLAP_MONTHS = 2


@dataclass(frozen=True)
class Flag:
    kind: str
    detail: str
    experiences: tuple[int, ...]
    review_only: bool = True


def parse_month(value: str | None, today: date) -> date | None:
    """Parse ``YYYY-MM``, ``MM/YYYY``, ``mois YYYY``, ``YYYY`` or a current marker."""
    if not value:
        return None
    text = value.strip().lower()
    if text in _CURRENT:
        return today.replace(day=1)
    match = re.fullmatch(r"(\d{4})[-/.](\d{1,2})(?:[-/.]\d{1,2})?", text)
    if match:
        year, month = int(match.group(1)), int(match.group(2))
    else:
        match = re.fullmatch(r"(\d{1,2})[-/.](\d{4})", text)
        if match:
            month, year = int(match.group(1)), int(match.group(2))
        else:
            match = re.fullmatch(r"([^\W\d]+)\.?\s+(\d{4})", text)
            if match and match.group(1) in _MONTHS:
                month, year = _MONTHS[match.group(1)], int(match.group(2))
            else:
                match = re.fullmatch(r"\d{4}", text)
                if not match:
                    return None
                year, month = int(text), 1
    return date(year, month, 1) if 1 <= month <= 12 else None


def _months(start: date, end: date) -> int:
    return (end.year - start.year) * 12 + end.month - start.month


def _may_be_concurrent(experience: dict) -> bool:
    text = " ".join(str(experience.get(key, "")) for key in ("poste", "type_contrat", "entreprise")).lower()
    return any(marker in text for marker in _CONCURRENT_OK)


def chronology_flags(experiences: list[dict], today: date | None = None) -> list[Flag]:
    today = today or date.today()
    parsed = []
    flags: list[Flag] = []
    for index, experience in enumerate(experiences):
        start = parse_month(experience.get("date_debut"), today)
        end = parse_month(experience.get("date_fin"), today)
        if start is None:
            flags.append(Flag("unparsed_dates", "start date not machine-readable", (index,)))
            continue
        if end is not None and end < start:
            flags.append(Flag("infeasible_dates", "end date precedes start date", (index,)))
            continue
        if start > today:
            flags.append(Flag("infeasible_dates", "start date is in the future", (index,)))
            continue
        parsed.append((index, start, end or today.replace(day=1), experience))

    parsed.sort(key=lambda item: item[1])
    for position, (index, start, end, experience) in enumerate(parsed):
        for other_index, other_start, other_end, other in parsed[position + 1:]:
            overlap = _months(other_start, min(end, other_end))
            if overlap < OVERLAP_MONTHS:
                continue
            # Consulting, part-time and similar work legitimately overlaps other roles.
            if _may_be_concurrent(experience) or _may_be_concurrent(other):
                continue
            flags.append(Flag("overlap_to_clarify", f"{overlap} months overlap", (index, other_index)))

    latest_end = None
    latest_index = None
    for index, start, end, _ in parsed:
        if latest_end is not None and _months(latest_end, start) >= GAP_MONTHS:
            flags.append(Flag("gap_to_clarify", f"{_months(latest_end, start)} months gap", (latest_index, index)))
        if latest_end is None or end > latest_end:
            latest_end, latest_index = end, index
    return flags


def total_experience_years(experiences: list[dict], today: date | None = None) -> float:
    """Years covered by the union of experience intervals, so overlaps count once."""
    today = today or date.today()
    intervals = []
    for experience in experiences:
        start = parse_month(experience.get("date_debut"), today)
        end = parse_month(experience.get("date_fin"), today) or today.replace(day=1)
        if start is not None and end >= start:
            intervals.append((start, end))
    months = 0
    current_start = current_end = None
    for start, end in sorted(intervals):
        if current_end is None or start > current_end:
            if current_end is not None:
                months += _months(current_start, current_end)
            current_start, current_end = start, end
        elif end > current_end:
            current_end = end
    if current_end is not None:
        months += _months(current_start, current_end)
    return months / 12
