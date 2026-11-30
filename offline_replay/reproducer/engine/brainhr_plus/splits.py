"""Split auditing with three separate outcomes for every check.

A check is never inferred from silence:
- ``disjoint_verified``: the field is present on every row of both splits and no value is shared;
- ``overlap_observed``: at least one value is shared;
- ``not_verifiable``: the field is missing on some rows, and nothing observed contradicts disjointness.

The policy states what is actually claimed. ``clean`` means every claimed separation is verified,
never that the splits are globally separate: unclaimed overlaps stay visible in ``checks``.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, Mapping

from .normalize import canonical

GROUP_KEYS = ("candidate_id", "offer_id", "mission_id", "template_id")
TEXT_KEY = "cv_text"
DISJOINT_VERIFIED = "disjoint_verified"
OVERLAP_OBSERVED = "overlap_observed"
NOT_VERIFIABLE = "not_verifiable"
REQUIRED = "disjoint_required"
NOT_CLAIMED = "not_claimed"


class LeakageError(ValueError):
    """A claimed separation is contradicted or cannot be verified."""


def _shingles(text: str, size: int = 5) -> set[str]:
    tokens = canonical(text).split()
    if len(tokens) <= size:
        return {" ".join(tokens)} if tokens else set()
    return {" ".join(tokens[i : i + size]) for i in range(len(tokens) - size + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if a or b else 0.0


def find_near_duplicates(
    left: Iterable[Mapping[str, Any]],
    right: Iterable[Mapping[str, Any]],
    threshold: float = 0.8,
    text_key: str = TEXT_KEY,
) -> list[dict[str, Any]]:
    """Exhaustive shingle comparison, adequate for corpora of a few thousand documents."""
    left_items = [(row.get("pair_id"), _shingles(str(row.get(text_key, "")))) for row in left]
    right_items = [(row.get("pair_id"), _shingles(str(row.get(text_key, "")))) for row in right]
    found = []
    for left_id, left_shingles in left_items:
        for right_id, right_shingles in right_items:
            score = jaccard(left_shingles, right_shingles)
            if score >= threshold:
                found.append({"left": left_id, "right": right_id, "jaccard": score})
    return found


def field_coverage(rows: Iterable[Mapping[str, Any]], key: str) -> dict[str, int]:
    present = missing = 0
    for row in rows:
        if row.get(key) not in (None, ""):
            present += 1
        else:
            missing += 1
    return {"present": present, "missing": missing}


def _requirement(policy: Mapping[str, Mapping[str, str]] | None, pair: str, key: str) -> str:
    """Without a policy, every separation is required: the strictest reading."""
    if policy is None:
        return REQUIRED
    return policy.get(pair, policy.get("*", {})).get(key, NOT_CLAIMED)


def _check(left: list, right: list, key: str, requirement: str) -> dict[str, Any]:
    left_cover, right_cover = field_coverage(left, key), field_coverage(right, key)
    shared = sorted({row[key] for row in left if row.get(key)} & {row[key] for row in right if row.get(key)})
    missing = left_cover["missing"] + right_cover["missing"]
    if shared:
        status = OVERLAP_OBSERVED
    elif missing or not left or not right:
        status = NOT_VERIFIABLE
    else:
        status = DISJOINT_VERIFIED
    return {
        "status": status,
        "requirement": requirement,
        "shared_count": len(shared),
        "shared_sample": shared[:20],
        "coverage": {"left": left_cover, "right": right_cover},
        "violates_claim": requirement == REQUIRED and status != DISJOINT_VERIFIED,
    }


def audit_splits(
    splits: Mapping[str, list[Mapping[str, Any]]],
    near_duplicate_threshold: float = 0.8,
    policy: Mapping[str, Mapping[str, str]] | None = None,
) -> dict[str, Any]:
    """Audit every pair of splits for every group key and for near-duplicate text."""
    report: dict[str, Any] = {
        "sizes": {name: len(rows) for name, rows in splits.items()},
        "checks": {},
        "overlaps": {},
        "near_duplicates": {},
        "near_duplicate_threshold": near_duplicate_threshold,
        "label_distribution": {name: dict(Counter(str(row.get("phi_gt")) for row in rows)) for name, rows in splits.items()},
    }
    violations = []
    for (left_name, left), (right_name, right) in combinations(splits.items(), 2):
        pair = f"{left_name}|{right_name}"
        checks = {key: _check(left, right, key, _requirement(policy, pair, key)) for key in GROUP_KEYS}
        report["checks"][pair] = checks
        report["overlaps"][pair] = {key: check["shared_sample"] for key, check in checks.items()}
        violations += [{"pair": pair, "key": key, "status": check["status"]} for key, check in checks.items() if check["violates_claim"]]

        # Empty text would compare as "no duplicate", so missing text is reported, never passed.
        text_missing = field_coverage(left, TEXT_KEY)["missing"] + field_coverage(right, TEXT_KEY)["missing"]
        duplicates = find_near_duplicates(left, right, near_duplicate_threshold) if not text_missing else []
        report["near_duplicates"][pair] = duplicates
        text_requirement = _requirement(policy, pair, TEXT_KEY)
        text_status = OVERLAP_OBSERVED if duplicates else (NOT_VERIFIABLE if text_missing else DISJOINT_VERIFIED)
        checks[TEXT_KEY] = {"status": text_status, "requirement": text_requirement, "shared_count": len(duplicates), "violates_claim": text_requirement == REQUIRED and text_status != DISJOINT_VERIFIED}
        if checks[TEXT_KEY]["violates_claim"]:
            violations.append({"pair": pair, "key": TEXT_KEY, "status": text_status})
    report["policy"] = dict(policy) if policy is not None else "all separations required"
    report["violations"] = violations
    report["clean"] = not violations
    return report


def require_clean(report: Mapping[str, Any]) -> None:
    if not report["clean"]:
        raise LeakageError(json.dumps(report["violations"], default=str)[:2000])


def manifest_hash(rows: Iterable[Mapping[str, Any]]) -> str:
    """Order-independent SHA-256 of a split, archived to freeze it before any evaluation."""
    digests = sorted(hashlib.sha256(json.dumps(row, sort_keys=True, ensure_ascii=False).encode()).hexdigest() for row in rows)
    return hashlib.sha256("\n".join(digests).encode()).hexdigest()


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
