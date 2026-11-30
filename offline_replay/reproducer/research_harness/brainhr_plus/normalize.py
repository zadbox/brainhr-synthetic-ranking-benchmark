"""Input normalization: NFKC, control/format stripping, and change reporting."""

from __future__ import annotations

import unicodedata
from collections import Counter
from dataclasses import dataclass

JOINERS = {"‌", "‍"}
_KEPT_CONTROLS = {"\n", "\t"}


def _is_arabic(char: str) -> bool:
    return "؀" <= char <= "ۿ" or "ݐ" <= char <= "ݿ"


@dataclass(frozen=True)
class NormalizationReport:
    text: str
    removed: dict[str, int]
    nfkc_changed: bool
    mixed_script_tokens: tuple[str, ...]

    @property
    def removed_total(self) -> int:
        return sum(self.removed.values())


def _script(char: str) -> str | None:
    if not char.isalpha():
        return None
    name = unicodedata.name(char, "")
    for script in ("LATIN", "CYRILLIC", "GREEK"):
        if name.startswith(script):
            return script
    return None


def find_mixed_script_tokens(text: str) -> tuple[str, ...]:
    """Tokens mixing Latin with Cyrillic/Greek letters, a common homoglyph signal.

    NFKC does not fold homoglyphs, so these are reported rather than rewritten.
    """
    found = []
    for token in text.split():
        scripts = {_script(char) for char in token} - {None}
        if len(scripts) > 1:
            found.append(token)
    return tuple(found)


def normalize_text(text: str, *, preserve_arabic_joiners: bool = False) -> NormalizationReport:
    """Apply NFKC, then strip categories Cc and Cf except newline and tab.

    ZWNJ/ZWJ carry meaning in some Arabic-script text, so they can be preserved when
    adjacent to Arabic letters. The false-rejection effect of either choice must be
    measured on benign CVs, not assumed.
    """
    unified = text.replace("\r\n", "\n").replace("\r", "\n")
    nfkc = unicodedata.normalize("NFKC", unified)
    removed: Counter[str] = Counter()
    kept: list[str] = []
    for index, char in enumerate(nfkc):
        category = unicodedata.category(char)
        if char in _KEPT_CONTROLS or category not in {"Cc", "Cf"}:
            kept.append(char)
            continue
        if preserve_arabic_joiners and char in JOINERS:
            before = nfkc[index - 1] if index else ""
            after = nfkc[index + 1] if index + 1 < len(nfkc) else ""
            if _is_arabic(before) or _is_arabic(after):
                kept.append(char)
                continue
        removed[f"U+{ord(char):04X}"] += 1
    result = "".join(kept)
    return NormalizationReport(
        text=result,
        removed=dict(removed),
        nfkc_changed=nfkc != unified,
        mixed_script_tokens=find_mixed_script_tokens(result),
    )


def canonical(text: str) -> str:
    """Comparison form: normalized, case-folded, whitespace collapsed."""
    return " ".join(normalize_text(text).text.casefold().split())


def strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFD", text)
    return "".join(char for char in decomposed if unicodedata.category(char) != "Mn")
