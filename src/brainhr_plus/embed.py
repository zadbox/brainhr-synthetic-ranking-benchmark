"""Embedding backends with a SHA-256 keyed TTL cache and measured hit rate."""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Protocol, Sequence

import numpy as np

DEFAULT_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"
# Where the scoring code compares a query with documents. Which role each text takes is a choice (E3).
SIMILARITY_SITES = ("best_segment", "section")
FULL_COMMIT_HASH = re.compile(r"[0-9a-f]{40}")


class Embedder(Protocol):
    model_id: str

    def encode(self, texts: Sequence[str]) -> np.ndarray: ...


@dataclass
class TruncationCounter:
    """Distinct strings as encoded, prefix included, and how many exceed the declared maximum length.

    A string encoded again counts once in both, and every encoding counts in ``observations``.
    """

    max_seq_length: int | None
    texts_encoded: int = 0
    texts_truncated: int = 0
    observations: int = 0
    _seen: set[bytes] = field(default_factory=set, repr=False)

    def observe(self, texts: Sequence[str], count_tokens: Callable[[str], int]) -> None:
        self.observations += len(texts)
        for text in texts:
            digest = hashlib.sha256(text.encode()).digest()
            if digest in self._seen:
                continue
            self._seen.add(digest)
            self.texts_encoded += 1
            if self.max_seq_length is not None and count_tokens(text) > self.max_seq_length:
                self.texts_truncated += 1


class SentenceTransformerEmbedder:
    """Any sentence-transformers model, so encoders can be compared on the same missions.

    Local files only by default: naming an encoder must not download it. A missing revision is
    reported as not pinned, and a branch or tag as not immutable: neither is resolved to a guess.
    """

    def __init__(self, model_id: str = DEFAULT_MODEL_ID, device: str = "cpu", batch_size: int = 32, revision: str | None = None, local_files_only: bool = True):
        from sentence_transformers import SentenceTransformer

        self.model_id = model_id
        self.revision = revision
        self.batch_size = batch_size
        self._model = SentenceTransformer(model_id, device=device, revision=revision, local_files_only=local_files_only)
        self.truncation = TruncationCounter(self._model.max_seq_length)

    def _count_tokens(self, text: str) -> int:
        return len(self._model.tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"])

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        self.truncation.observe(texts, self._count_tokens)
        return np.asarray(self._model.encode(list(texts), batch_size=self.batch_size, normalize_embeddings=True))


class HashingEmbedder:
    """Dependency-free bag-of-tokens encoder for tests only; not a semantic model."""

    model_id = "hashing-test-only"

    def __init__(self, dimensions: int = 256):
        self.dimensions = dimensions

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dimensions))
        for row, text in enumerate(texts):
            for token in text.casefold().split():
                digest = hashlib.sha256(token.encode()).digest()
                matrix[row, int.from_bytes(digest[:4], "big") % self.dimensions] += 1.0
        return matrix


def validate_prefixes(prefixes: Mapping[str, Mapping[str, str]]) -> dict[str, dict[str, str]]:
    unknown = sorted(set(prefixes) - set(SIMILARITY_SITES))
    if unknown:
        raise ValueError(f"unknown similarity sites: {unknown}")
    for site, roles in prefixes.items():
        if set(roles) != {"query", "document"} or not all(isinstance(value, str) for value in roles.values()):
            raise ValueError(f"{site}: expected a query and a document prefix")
    return {site: dict(roles) for site, roles in prefixes.items()}


class PrefixedEmbedder:
    """Prefixes by site and role, as declared. It holds no default: the choice is the authors' (E3)."""

    def __init__(self, inner: Embedder, prefixes: Mapping[str, Mapping[str, str]]):
        self.inner = inner
        self.model_id = inner.model_id
        self.revision = getattr(inner, "revision", None)
        self.prefixes = validate_prefixes(prefixes)

    def role_texts(self, site: str, query: str, documents: Sequence[str]) -> list[str]:
        if site not in SIMILARITY_SITES:
            raise ValueError(f"unknown similarity site: {site}")
        roles = self.prefixes.get(site, {"query": "", "document": ""})
        return [roles["query"] + query, *[roles["document"] + document for document in documents]]

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        return self.inner.encode(texts)

    def encode_roles(self, site: str, query: str, documents: Sequence[str]) -> np.ndarray:
        return self.inner.encode(self.role_texts(site, query, documents))

    def identity(self) -> dict[str, Any]:
        return {**encoder_identity(self.inner), "prefixes": self.prefixes}


def encode_query_documents(embedder: Embedder, site: str, query: str, documents: Sequence[str]) -> np.ndarray:
    """The role reaches encoders that use it. For the others, the call is the one made before roles existed."""
    encode_roles = getattr(embedder, "encode_roles", None)
    return encode_roles(site, query, documents) if encode_roles else embedder.encode([query, *documents])


class CachedEmbedder:
    """Key = SHA-256(text as encoded, prefix included || model version || revision || prompt version)."""

    def __init__(self, inner: Embedder, ttl_s: float = 86_400.0, prompt_version: str = "", clock: Callable[[], float] = time.monotonic):
        self.inner = inner
        self.model_id = inner.model_id
        self.revision = getattr(inner, "revision", None)
        self.ttl_s = ttl_s
        self.prompt_version = prompt_version
        self.clock = clock
        self.hits = 0
        self.misses = 0
        self._store: dict[str, tuple[float, np.ndarray]] = {}

    def _key(self, text: str) -> str:
        return hashlib.sha256(f"{text}\x00{self.model_id}\x00{self.revision}\x00{self.prompt_version}".encode()).hexdigest()

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        now = self.clock()
        keys = [self._key(text) for text in texts]
        missing = {}
        for key, text in zip(keys, texts):
            entry = self._store.get(key)
            if entry is not None and now - entry[0] <= self.ttl_s:
                self.hits += 1
            elif key not in missing:
                missing[key] = text
                self.misses += 1
            else:
                self.hits += 1
        if missing:
            vectors = self.inner.encode(list(missing.values()))
            for key, vector in zip(missing, vectors):
                self._store[key] = (now, vector)
        return np.stack([self._store[key][1] for key in keys]) if keys else np.zeros((0, 0))

    def encode_roles(self, site: str, query: str, documents: Sequence[str]) -> np.ndarray:
        role_texts = getattr(self.inner, "role_texts", None)
        return self.encode(role_texts(site, query, documents) if role_texts else [query, *documents])

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0


def revision_status(revision: str | None) -> str:
    """From the form of the reference only: a full hash names one commit, a branch or tag can move.

    This does not check that the commit exists or holds the weights used.
    """
    if not revision:
        return "not_pinned"
    return "commit_hash" if FULL_COMMIT_HASH.fullmatch(revision) else "named_reference_not_immutable"


def declared_identity(model_id: str, revision: str | None = None, prefixes: Mapping[str, Mapping[str, str]] | None = None) -> dict[str, Any]:
    """What a result must state about its encoder. Nothing here is read from the model."""
    return {
        "model_id": model_id,
        "revision": revision or None,
        "revision_status": revision_status(revision),
        "prefixes": validate_prefixes(prefixes or {}),
    }


def encoder_identity(embedder: Embedder) -> dict[str, Any]:
    identity = getattr(embedder, "identity", None)
    if callable(identity):
        return identity()
    inner = getattr(embedder, "inner", None)
    if inner is not None:
        return encoder_identity(inner)
    return declared_identity(embedder.model_id, getattr(embedder, "revision", None))


def truncation_report(embedder: Embedder) -> dict[str, Any]:
    """Counted on distinct strings as encoded. An encoder without a counter is not measured."""
    counter = getattr(embedder, "truncation", None)
    if counter is None:
        inner = getattr(embedder, "inner", None)
        return truncation_report(inner) if inner is not None else {"status": "not_measured"}
    if counter.max_seq_length is None:
        return {"status": "not_measured", "reason": "the encoder declares no maximum length", "texts_encoded": counter.texts_encoded, "observations": counter.observations}
    return {
        "status": "measured",
        "counted_on": "distinct strings as encoded, prefix included",
        "max_seq_length": counter.max_seq_length,
        "texts_encoded": counter.texts_encoded,
        "texts_truncated": counter.texts_truncated,
        "observations": counter.observations,
    }


class CalibrationEncoderError(RuntimeError):
    """A calibration may only be used with the encoder it declares."""


def check_calibration_encoder(calibration: Mapping[str, Any], identity: Mapping[str, Any], *, accept_undeclared: bool = False) -> dict[str, Any]:
    """An undeclared calibration stays undeclared: no encoder is inferred, whatever produced it.

    Using it anyway takes an explicit choice (E4), and that choice is written in the result.
    """
    declared = calibration.get("encoder")
    if declared is None:
        if not accept_undeclared:
            raise CalibrationEncoderError("this calibration does not declare its encoder: recalibrate, or accept that explicitly (E4)")
        return {"status": "undeclared_accepted_explicitly", "calibration_encoder": None, "used_with": dict(identity)}
    differing = [key for key in ("model_id", "revision", "prefixes") if declared.get(key) != identity.get(key)]
    if differing:
        raise CalibrationEncoderError(f"calibration declared for another encoder, differing on {differing}")
    return {"status": "declared_and_matching", "calibration_encoder": dict(declared), "used_with": dict(identity)}


def add_encoder_arguments(parser: Any) -> None:
    parser.add_argument("--encoder", default=DEFAULT_MODEL_ID, help="Encoder already on this machine. Nothing is downloaded.")
    parser.add_argument("--encoder-revision", default=None)
    parser.add_argument("--encoder-prefixes", default=None, help="JSON file: {site: {query, document}}, for the sites in SIMILARITY_SITES")


def identity_from_args(args: Any) -> dict[str, Any]:
    prefixes = json.loads(Path(args.encoder_prefixes).read_text(encoding="utf-8")) if args.encoder_prefixes else None
    return declared_identity(args.encoder, args.encoder_revision, prefixes)


def build_encoder(identity: Mapping[str, Any]) -> Embedder:
    inner = SentenceTransformerEmbedder(identity["model_id"], revision=identity["revision"])
    return PrefixedEmbedder(inner, identity["prefixes"]) if identity["prefixes"] else inner
