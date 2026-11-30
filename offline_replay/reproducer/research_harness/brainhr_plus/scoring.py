"""Scoring with an explicit [0, 1] range at every step.

Differences from the initial manuscript, each answering a reviewer point:
- cosine similarities are clipped at 0, so no term can be negative;
- conformity uses the maximum of its signals, because the weighted 0.4/0.3/0.3 form caps
  non-exact matches at 0.6, below the 0.72 threshold, if the synonym signal is at most 1;
- the experience bonus is capped and S* is clipped to 1, so fusion with r(C) shares one scale;
- section weights renormalize over the sections the offer actually requests.

All values in ``ScoringConfig`` are defaults, not calibrated results. ``calibrate_tau``
and ``sweep`` must be run on the validation split before any evaluation.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from .normalize import canonical, strip_accents

SECTIONS = ("tech", "exp", "formation", "transversal", "languages", "certifications")
RERANK_SECTIONS = {"tech": 0.35, "experience": 0.35, "trajectory": 0.20, "transversal": 0.10}


@dataclass(frozen=True)
class ScoringConfig:
    tau: float = 0.72
    alpha: float = 0.05
    lam: float = 0.6
    top_k: int = 10
    # ISO date used for open-ended roles. None means today, which makes a result depend on the run date.
    reference_date: str | None = None
    bonus_cap: float = 0.15
    bonus_bands: tuple[tuple[float, float], ...] = ((0.90, 0.15), (0.80, 0.10), (0.70, 0.05))
    section_weights: dict[str, float] = field(
        default_factory=lambda: {
            "tech": 0.40,
            "exp": 0.35,
            "formation": 0.15,
            "transversal": 0.05,
            "languages": 0.03,
            "certifications": 0.02,
        }
    )
    rerank_weights: dict[str, float] = field(default_factory=lambda: dict(RERANK_SECTIONS))

    def to_dict(self) -> dict:
        return asdict(self)


NUMBER_DOMAINS = {
    # tau compares with signals on [0, 1].
    "tau": (lambda value: 0.0 <= value <= 1.0, "between 0 and 1"),
    # (1 - alpha)^n must stay a penalty, not an elimination (Eq. 6); 0 means no penalty.
    "alpha": (lambda value: 0.0 <= value < 1.0, "at least 0 and below 1"),
    # The LLM calibration only retains values strictly inside; 0 and 1 are ablations of its curve.
    "lam": (lambda value: 0.0 < value < 1.0, "strictly between 0 and 1"),
}


def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def calibration_parameter_problems(calibration: Any, required: Iterable[str] = ("tau", "alpha", "lam", "top_k", "section_weights")) -> list[str]:
    """Types, finiteness and the domains the method already implies, for the values present and those required.

    It does not say that a value is good, and it chooses none. Weights need not sum to 1, since they
    are renormalized over the requested sections.
    """
    if not isinstance(calibration, Mapping):
        return ["the calibration must be an object"]
    problems = [f"{key} is missing" for key in required if key not in calibration]
    for key, (inside, meaning) in NUMBER_DOMAINS.items():
        if key in calibration and not (_finite_number(calibration[key]) and inside(calibration[key])):
            problems.append(f"{key} must be a finite number {meaning}, got {calibration[key]!r}")
    if "top_k" in calibration:
        top_k = calibration["top_k"]
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            problems.append(f"top_k must be a positive integer, got {top_k!r}")
    if "section_weights" in calibration:
        weights = calibration["section_weights"]
        if not isinstance(weights, Mapping) or not weights:
            problems.append(f"section_weights must be a non-empty object, got {weights!r}")
        else:
            unknown = sorted(str(name) for name in weights if name not in SECTIONS)
            if unknown:
                problems.append(f"section_weights names unknown sections: {unknown}")
            if not all(_finite_number(value) and value >= 0.0 for value in weights.values()):
                problems.append("section_weights must be finite and not negative")
            elif not sum(weights.values()) > 0.0:
                problems.append("section_weights must not all be 0")
    return problems


def clipped_cosine(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity clipped to [0, 1]; zero vectors score 0."""
    norm = float(np.linalg.norm(a) * np.linalg.norm(b))
    if norm == 0.0:
        return 0.0
    return float(np.clip(np.dot(a, b) / norm, 0.0, 1.0))


def lexical_form(text: str) -> str:
    return strip_accents(canonical(text))


def _contains_phrase(haystack: str, phrase: str) -> bool:
    needle = lexical_form(phrase)
    return bool(needle) and f" {needle} " in f" {haystack} "


def conformity_score(
    criterion: str,
    cv_text: str,
    synonyms: Iterable[str],
    semantic_similarity: float,
) -> dict[str, float]:
    """Return the three signals on a common [0, 1] scale and their maximum."""
    haystack = " ".join(
        token.strip(",.;:()[]/") for token in lexical_form(cv_text).split()
    )
    exact = 1.0 if _contains_phrase(haystack, criterion) else 0.0
    synonym = 1.0 if any(_contains_phrase(haystack, item) for item in synonyms) else 0.0
    semantic = float(np.clip(semantic_similarity, 0.0, 1.0))
    return {"exact": exact, "synonym": synonym, "semantic": semantic, "score": max(exact, synonym, semantic)}


def phi(scores: Sequence[float], tau: float) -> int:
    """Eq. 2: 1 only if every must-have score reaches tau. No criteria means pass."""
    return int(all(score >= tau for score in scores))


def base_score(similarities: dict[str, float], requested: Iterable[str], weights: dict[str, float]) -> float:
    """Eq. 4 with weights renormalized over requested sections; a missing CV section scores 0."""
    active = [section for section in requested if weights.get(section, 0.0) > 0.0]
    total = sum(weights[section] for section in active)
    if total == 0.0:
        return 0.0
    weighted = sum(weights[section] * similarities.get(section, 0.0) for section in active)
    return float(np.clip(weighted / total, 0.0, 1.0))


def penalized_score(base: float, missing_nice_to_have: int, alpha: float) -> float:
    """Eq. 6: geometric penalty, non-eliminatory unless base is already 0."""
    return base * (1.0 - alpha) ** missing_nice_to_have


def experience_bonus(match_scores: Iterable[float], bands: Sequence[tuple[float, float]], cap: float) -> float:
    """Eq. 5, corrected: sum of beta_k over matched criteria, capped."""
    total = 0.0
    for score in match_scores:
        for threshold, beta in bands:
            if score >= threshold:
                total += beta
                break
    return min(total, cap)


def pre_rank_score(phi_value: int, penalized: float, bonus: float) -> float:
    """Eq. 7, clipped so S* is in [0, 1]."""
    return float(phi_value * min(1.0, penalized + bonus))


def rerank_score(section_scores: dict[str, float], weights: dict[str, float]) -> float:
    """r(C): fixed aggregate of verified section scores, computed outside the model.

    The ranking input is therefore a structured, verifiable rationale. No claim is made
    that free-form reasoning text reflects the model's internal decision process.
    """
    total = sum(weights.values())
    weighted = sum(weight * float(np.clip(section_scores.get(name, 0.0), 0.0, 1.0)) for name, weight in weights.items())
    return weighted / total if total else 0.0


def final_score(s_star: float, r: float | None, lam: float) -> float:
    """Eq. 8. Without a usable r(C), the score stays S* and the caller records why."""
    return s_star if r is None else lam * s_star + (1.0 - lam) * r


TAU_GRID = tuple(round(0.40 + 0.05 * step, 2) for step in range(12))


def calibrate_tau(
    scores: Sequence[Sequence[float]],
    labels: Sequence[int],
    grid: Sequence[float] | None = None,
) -> dict[str, float]:
    """Pick tau maximizing F1 of phi on validation data. Ties prefer the lower tau,
    which favours recall because exclusion at this layer is irreversible."""
    if len(scores) != len(labels) or not labels:
        raise ValueError("scores and labels must be non-empty and aligned")
    candidates = grid if grid is not None else TAU_GRID
    best: dict[str, float] | None = None
    for tau in candidates:
        tp = fp = fn = 0
        for row, label in zip(scores, labels):
            predicted = phi(row, tau)
            tp += int(predicted == 1 and label == 1)
            fp += int(predicted == 1 and label == 0)
            fn += int(predicted == 0 and label == 1)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        if best is None or f1 > best["f1"]:
            best = {"tau": float(tau), "f1": f1, "precision": precision, "recall": recall}
    return best


def sweep(values: Iterable[float], objective: Callable[[float], float]) -> dict:
    """Evaluate ``objective`` on a validation grid and keep the full curve for reporting."""
    curve = [{"value": float(value), "objective": float(objective(value))} for value in values]
    best = max(curve, key=lambda point: point["objective"])
    return {"best": best["value"], "curve": curve}
