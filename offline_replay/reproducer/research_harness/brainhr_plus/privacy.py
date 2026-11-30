"""Data-flow control: what may leave the host, in what form, with an auditable ledger.

Separates two concepts the manuscript conflated:
- data sovereignty: where processing happens. ``strict_local`` guarantees no egress at all.
- data privacy: what personal data a processor sees. Pseudonymization reduces identifiability
  but pseudonymized CVs generally remain personal data under the GDPR.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlparse

DROPPED_ROOTS = ("identite", "mobilite", "autres", "informations_personnelles")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
# Requires a + or leading 0, so date ranges such as "2019-01 2022-06" are not scrubbed.
_PHONE = re.compile(r"(?<![\d-])(?:\+\d|0)(?:[\s.\-()]*\d){8,14}(?!\d)")
_URL = re.compile(r"(?:https?://|www\.|linkedin\.com/)\S+", re.IGNORECASE)
_LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


class EgressBlocked(RuntimeError):
    """A payload was refused before leaving the host."""


def scrub_text(text: str) -> str:
    text = _EMAIL.sub("[EMAIL]", text)
    text = _URL.sub("[URL]", text)
    return _PHONE.sub("[PHONE]", text)


def _identity_terms(cv_json: dict[str, Any]) -> list[str]:
    identity = cv_json.get("identite") or {}
    terms: list[str] = []
    if isinstance(identity, dict):
        for value in identity.values():
            if isinstance(value, str) and len(value.strip()) >= 2:
                terms.append(value.strip())
            elif isinstance(value, list):
                terms.extend(str(item).strip() for item in value if len(str(item).strip()) >= 2)
    return sorted(set(terms), key=len, reverse=True)


def pseudonymize_cv(cv_json: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Drop identity and personal roots; replace identity terms found in free text.

    Returns the projected CV and the identity terms, used later by ``assert_no_identity``.
    Employers, schools and cities are kept because they drive matching, which means the
    output can stay re-identifiable.
    """
    terms = _identity_terms(cv_json)
    patterns = [re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", re.IGNORECASE) for term in terms]

    def clean(value: Any) -> Any:
        if isinstance(value, dict):
            return {key: clean(item) for key, item in value.items()}
        if isinstance(value, list):
            return [clean(item) for item in value]
        if isinstance(value, str):
            for pattern in patterns:
                value = pattern.sub("[CANDIDATE]", value)
            return scrub_text(value)
        return value

    projected = {key: clean(value) for key, value in copy.deepcopy(cv_json).items() if key not in DROPPED_ROOTS}
    return projected, terms


def assert_no_identity(payload: str, identity_terms: list[str]) -> None:
    lowered = payload.casefold()
    leaked = [term for term in identity_terms if term.casefold() in lowered]
    if leaked or _EMAIL.search(payload):
        raise EgressBlocked(f"payload contains {len(leaked)} identity term(s) or an email address")


def is_local_endpoint(base_url: str) -> bool:
    return (urlparse(base_url).hostname or "") in _LOCAL_HOSTS


@dataclass
class EgressLedger:
    """Metadata only: never stores the payload, so the ledger itself holds no CV data."""

    records: list[dict[str, Any]] = field(default_factory=list)

    def record(self, *, stage: str, endpoint: str, external: bool, allowed: bool, payload: str, reason: str) -> None:
        self.records.append(
            {
                "stage": stage,
                "endpoint": endpoint,
                "external": external,
                "allowed": allowed,
                "payload_sha256": hashlib.sha256(payload.encode()).hexdigest(),
                "payload_chars": len(payload),
                "reason": reason,
            }
        )

    def summary(self) -> dict[str, int]:
        return {
            "calls": len(self.records),
            "external_sent": sum(1 for r in self.records if r["external"] and r["allowed"]),
            "external_blocked": sum(1 for r in self.records if r["external"] and not r["allowed"]),
        }

    def to_json(self) -> str:
        return json.dumps(self.records, ensure_ascii=False, indent=2)
