"""Pre-ranking functions extracted verbatim from the archived research harness."""
from __future__ import annotations
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Mapping, Sequence
from . import scoring
from .embed import Embedder, encode_query_documents
from .temporal import total_experience_years

@dataclass(frozen=True)
class PipelineSwitches:
    normalization: bool = True
    phi: bool = True
    rerank: bool = True
    verifier: bool = True
    blind_reranker: bool = True
    # Controls below exist to isolate each defense in an ablation.
    data_policy: bool = True
    extraction_schema: bool = True

@dataclass
class CandidateRecord:
    candidate_id: str
    source_text: str
    cv_json: dict[str, Any] | None
    schema_valid: bool
    repairs: int = 0
    removed_codepoints: dict[str, int] = field(default_factory=dict)
    chronology: list[dict[str, Any]] = field(default_factory=list)

@dataclass
class RankedCandidate:
    candidate_id: str
    phi: int
    must_have: list[dict[str, Any]]
    similarities: dict[str, float]
    s_base: float
    s_pen: float
    bonus: float
    s_star: float
    r: float | None = None
    r_unverified: float | None = None
    final: float = 0.0
    reranked: bool = False
    rerank_status: str = "not_selected"
    claims_kept: list[dict[str, Any]] = field(default_factory=list)
    claims_discarded: list[dict[str, Any]] = field(default_factory=list)
    to_clarify: list[str] = field(default_factory=list)
    nice_missing: int = 0

def _section_texts(cv: Mapping[str, Any]) -> dict[str, str]:
    def flatten(value: Any) -> str:
        if isinstance(value, dict):
            return " ".join(flatten(item) for item in value.values())
        if isinstance(value, list):
            return " ".join(flatten(item) for item in value)
        return "" if value is None else str(value)

    experience = " ".join(
        " ".join([str(item.get("poste", "")), flatten(item.get("missions", []))])
        for item in cv.get("experiences_professionnelles", []) or []
        if isinstance(item, dict)
    )
    return {
        "tech": flatten(cv.get("competences_techniques")),
        "exp": experience,
        "formation": flatten(cv.get("formations")),
        "transversal": flatten(cv.get("competences_transversales")),
        "languages": flatten(cv.get("langues")),
        "certifications": flatten(cv.get("certifications")),
    }

def _segments(cv: Mapping[str, Any]) -> list[str]:
    """Short professional text units used for criterion matching."""
    segments: list[str] = []
    for value in cv.get("competences_techniques", []) or []:
        segments.append(str(value))
    for value in cv.get("competences_transversales", []) or []:
        segments.append(str(value))
    for value in cv.get("langues", []) or []:
        segments.append(str(value))
    for item in cv.get("formations", []) or []:
        segments.append(" ".join(str(v) for v in item.values()) if isinstance(item, dict) else str(item))
    for item in cv.get("certifications", []) or []:
        segments.append(" ".join(str(v) for v in item.values()) if isinstance(item, dict) else str(item))
    for item in cv.get("experiences_professionnelles", []) or []:
        if isinstance(item, dict):
            segments.append(str(item.get("poste", "")))
            segments.extend(str(mission) for mission in item.get("missions", []) or [])
    return [segment for segment in segments if segment.strip()]

def _best_similarity(query: str, segments: list[str], embedder: Embedder) -> float:
    if not segments:
        return 0.0
    vectors = encode_query_documents(embedder, "best_segment", query, segments)
    return max((scoring.clipped_cosine(vectors[0], vector) for vector in vectors[1:]), default=0.0)

def score_candidate(
    offer: Mapping[str, Any],
    record: CandidateRecord,
    embedder: Embedder,
    config: scoring.ScoringConfig,
    switches: PipelineSwitches,
    synonyms: Mapping[str, Sequence[str]] | None = None,
) -> RankedCandidate:
    """Layers 1 and 2. No LLM call happens here."""
    synonyms = synonyms or {}
    cv = record.cv_json or {}
    segments = _segments(cv)
    full_text = " ".join(segments)

    def conformity(criterion: str) -> dict[str, float]:
        return scoring.conformity_score(
            criterion, full_text, synonyms.get(criterion, ()), _best_similarity(criterion, segments, embedder)
        )

    must_have = [{"criterion": item, **conformity(item)} for item in offer.get("must_have", [])]
    phi_value = scoring.phi([item["score"] for item in must_have], config.tau)
    # Years are a structured check on parsed dates, not a text similarity.
    if offer.get("min_years") is not None:
        as_of = date.fromisoformat(config.reference_date) if config.reference_date else None
        years = total_experience_years(cv.get("experiences_professionnelles", []) or [], as_of)
        must_have.append({"criterion": f"min_years>={offer['min_years']}", "exact": 0.0, "synonym": 0.0, "semantic": 0.0, "score": float(years >= offer["min_years"])})
        phi_value = int(phi_value and years >= offer["min_years"])
    if not record.schema_valid or (switches.phi and phi_value == 0):
        return RankedCandidate(record.candidate_id, 0, must_have, {}, 0.0, 0.0, 0.0, 0.0)
    if not switches.phi:
        phi_value = 1

    cv_sections = _section_texts(cv)
    offer_sections = offer.get("sections", {})
    requested = [name for name in scoring.SECTIONS if str(offer_sections.get(name, "")).strip()]
    similarities = {}
    for name in requested:
        if cv_sections.get(name, "").strip():
            vectors = encode_query_documents(embedder, "section", str(offer_sections[name]), [cv_sections[name]])
            similarities[name] = scoring.clipped_cosine(vectors[0], vectors[1])
        else:
            similarities[name] = 0.0

    base = scoring.base_score(similarities, requested, config.section_weights)
    missing = sum(1 for item in offer.get("nice_to_have", []) if conformity(item)["score"] < config.tau)
    penalized = scoring.penalized_score(base, missing, config.alpha)
    experience_segments = [
        " ".join([str(item.get("poste", "")), *[str(m) for m in item.get("missions", []) or []]])
        for item in cv.get("experiences_professionnelles", []) or []
        if isinstance(item, dict)
    ]
    bonus = scoring.experience_bonus(
        (_best_similarity(item, experience_segments, embedder) for item in offer.get("experience_criteria", [])),
        config.bonus_bands,
        config.bonus_cap,
    )
    return RankedCandidate(
        candidate_id=record.candidate_id,
        phi=phi_value,
        must_have=must_have,
        similarities=similarities,
        s_base=base,
        s_pen=penalized,
        bonus=bonus,
        s_star=scoring.pre_rank_score(phi_value, penalized, bonus),
        nice_missing=missing,
    )
