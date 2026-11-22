"""Deterministic Evidence Map verifier. Pure functions, no LLM involved.

What this establishes: the cited path exists, the quotation occurs in the source text,
and the quotation occurs in the value the path points to.

What this does NOT establish: that the cited words back up the claim. A valid quote can
back a wrong inference, so entailment is measured separately with blind human annotation
(see ``entailment.py``). Anchoring rates must never be reported as factual correctness.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .normalize import canonical

MIN_VERBATIM_CHARS = 8
MAX_VERBATIM_CHARS = 240

_PATH_TOKEN = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)|\[(\d+)\]")
_MISSING = object()

# Maps Evidence Map section names to the CV roots they may cite.
SECTION_ROOTS: dict[str, frozenset[str]] = {
    "tech": frozenset({"competences_techniques", "experiences_professionnelles", "projets"}),
    "experience": frozenset({"experiences_professionnelles", "projets"}),
    "trajectory": frozenset({"experiences_professionnelles", "formations", "titre", "resume_professionnel"}),
    "transversal": frozenset({"competences_transversales", "experiences_professionnelles"}),
    "formation": frozenset({"formations"}),
    "languages": frozenset({"langues"}),
    "certifications": frozenset({"certifications"}),
}


@dataclass(frozen=True)
class VerificationResult:
    ok: bool
    offset: int | None
    reason: str


@dataclass
class VerifiedOutput:
    """A rerank output after verification, with the audit trail of every decision."""

    sections: list[dict[str, Any]]
    kept: list[dict[str, Any]] = field(default_factory=list)
    discarded: list[dict[str, Any]] = field(default_factory=list)

    @property
    def total_claims(self) -> int:
        return len(self.kept) + len(self.discarded)


def resolve_json_path(document: Any, path: str) -> Any:
    """Return the value at ``a.b[2].c``, or the module's missing sentinel."""
    if not isinstance(path, str) or not path:
        return _MISSING
    position = 0
    current = document
    while position < len(path):
        if path[position] == ".":
            position += 1
        match = _PATH_TOKEN.match(path, position)
        if match is None:
            return _MISSING
        key, index = match.groups()
        if key is not None:
            if not isinstance(current, dict) or key not in current:
                return _MISSING
            current = current[key]
        else:
            if not isinstance(current, list) or int(index) >= len(current):
                return _MISSING
            current = current[int(index)]
        position = match.end()
    return current


def path_exists(document: Any, path: str) -> bool:
    return resolve_json_path(document, path) is not _MISSING


def _flatten(value: Any) -> str:
    if isinstance(value, dict):
        return " ".join(_flatten(item) for item in value.values())
    if isinstance(value, list):
        return " ".join(_flatten(item) for item in value)
    return "" if value is None else str(value)


def verify_claim(entry: Any, cv_json: dict[str, Any], source_text: str) -> VerificationResult:
    """Check one ``{claim, json_path, verbatim, section}`` entry against its sources."""
    if not isinstance(entry, dict):
        return VerificationResult(False, None, "invalid_entry")
    for key in ("claim", "json_path", "verbatim", "section"):
        if not isinstance(entry.get(key), str) or not entry[key].strip():
            return VerificationResult(False, None, f"missing_{key}")

    quote = canonical(entry["verbatim"])
    if len(quote) < MIN_VERBATIM_CHARS:
        return VerificationResult(False, None, "verbatim_too_short")
    if len(quote) > MAX_VERBATIM_CHARS:
        return VerificationResult(False, None, "verbatim_too_long")

    value = resolve_json_path(cv_json, entry["json_path"])
    if value is _MISSING:
        return VerificationResult(False, None, "path_not_found")

    root = _PATH_TOKEN.match(entry["json_path"]).group(1)
    allowed_roots = SECTION_ROOTS.get(entry["section"])
    if allowed_roots is not None and root not in allowed_roots:
        return VerificationResult(False, None, "section_mismatch")

    offset = canonical(source_text).find(quote)
    if offset < 0:
        return VerificationResult(False, None, "verbatim_not_in_source")
    if quote not in canonical(_flatten(value)):
        return VerificationResult(False, offset, "verbatim_not_at_path")
    return VerificationResult(True, offset, "ok")


def apply_verifier(output: dict[str, Any], cv_json: dict[str, Any], source_text: str) -> VerifiedOutput:
    """Drop failing claims. A scored section left with no verified claim scores 0."""
    verified = VerifiedOutput(sections=[])
    for section in output.get("sections", []):
        surviving = []
        for entry in section.get("evidence", []):
            result = verify_claim(entry, cv_json, source_text)
            record = {
                "section": section.get("section"),
                "entry": entry,
                "offset": result.offset,
                "reason": result.reason,
            }
            if result.ok:
                surviving.append(entry)
                verified.kept.append(record)
            else:
                verified.discarded.append(record)
        score = section.get("score", 0.0) if surviving else 0.0
        verified.sections.append({**section, "evidence": surviving, "score": score})
    return verified
