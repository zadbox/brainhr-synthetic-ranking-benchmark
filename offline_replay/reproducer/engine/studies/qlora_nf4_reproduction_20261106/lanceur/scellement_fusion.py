#!/usr/bin/env python3
"""Source-aware seal for the frozen synthetic + real-AI corpus."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Mapping

HERE = Path(__file__).resolve().parent
ETUDE = HERE.parent
ROOT = ETUDE.parents[1]
sys.path.insert(0, str(HERE))
import protocole as P
import scellement_unifie as SU

ASSEMBLEUR = ETUDE / "runs/corpus_unifie_20261110/outils/assembler_corpus.py"
SPEC_PATH = ETUDE / "runs/fusion_reelle_20261110/SPECIFICATION_REELLE_1_3.json"
CONFIG_PATH = ETUDE / "runs/fusion_reelle_20261110/COMPOSITION_FIGEE.json"
POLITIQUE = "fusion_reelle_ia_v1"
SOURCES = ("vision_1000", "synthetique_v4_4", "reel_ia")
ROLES = ("extract", "mh", "nh", "rerank")
SHARED_TEMPLATES = (
    "vision_1000::classic",
    "vision_1000::sidebar",
    "vision_1000::two_column",
    "reel_ia::real-extract-v1.3",
    "reel_ia::real-mh-v1.3",
    "reel_ia::real-nh-v1.3",
    "reel_ia::real-rerank-v1.3",
)
V44 = "synthetique_v4_4"


def _module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"module absent: {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


A = _module("fusion_assembler", ASSEMBLEUR)
K = A.K
V = A.V
SPEC_BYTES = SPEC_PATH.read_bytes()
SPEC_SHA = hashlib.sha256(SPEC_BYTES).hexdigest()
SPEC = K.lire_json_strict(SPEC_BYTES.decode("utf-8"))
OUTILS = {
    **SU.OUTILS,
    "lanceur/scellement_fusion.py": Path(__file__).resolve(),
    "lanceur/scellement_unifie.py": HERE / "scellement_unifie.py",
    "lanceur/protocole.py": HERE / "protocole.py",
    "runs/corpus_unifie_20261110/outils/assembler_corpus.py": ASSEMBLEUR,
    "runs/fusion_reelle_20261110/SPECIFICATION_REELLE_1_3.json": SPEC_PATH,
    "paires/commun.py": ETUDE / "paires/commun.py",
    "paires/valider_paires.py": ETUDE / "paires/valider_paires.py",
    "paires/separation_contenus.py": ETUDE / "paires/separation_contenus.py",
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _json_bytes(value) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode()


def _refuse(reason: str, detail=None):
    raise P.Refus(P.REFUS_DONNEES, reason, detail)


def _load_config(path: Path) -> tuple[dict, str]:
    try:
        raw = Path(path).read_bytes()
    except OSError as exc:
        raise P.Refus(
            P.REFUS_ENVIRONNEMENT, "composition_figee_absente_ou_illisible", str(exc)
        ) from None
    c = K.lire_json_strict(raw.decode("utf-8"))
    if not isinstance(c, dict) or c.get("status") != "frozen":
        _refuse("composition_not_frozen")
    if c.get("policy") != POLITIQUE or c.get("real_spec_sha256") != SPEC_SHA:
        _refuse("composition_policy_or_real_spec_mismatch")
    counts = c.get("expected_counts")
    if not isinstance(counts, dict) or set(counts) != {"train", "validation", "test"}:
        _refuse("composition_counts_missing")
    for split in counts:
        if not isinstance(counts[split], dict) or set(counts[split]) != set(SOURCES):
            _refuse("composition_sources_incomplete", split)
        for source in SOURCES:
            roles = counts[split][source]
            if (
                not isinstance(roles, dict)
                or set(roles) != set(ROLES)
                or any(type(n) is not int or n < 0 for n in roles.values())
            ):
                _refuse(
                    "composition_role_counts_invalid",
                    {"split": split, "source": source},
                )
    return c, sha256(_json_bytes(c))


def tools_hashes() -> dict:
    missing = [name for name, path in OUTILS.items() if not path.is_file()]
    if missing:
        raise P.Refus(P.REFUS_ENVIRONNEMENT, "outil_de_scellement_absent", missing)
    return {name: P.sha256_fichier(path) for name, path in OUTILS.items()}


def _read(path: Path):
    rows, digest, _ = P.lire_jsonl(Path(path))
    return rows, digest


def _source_rows(rows):
    out = {s: [] for s in SOURCES}
    for row in rows:
        source = row.get("source_id")
        if source not in out:
            _refuse(
                "source_inconnue", {"pair_id": row.get("pair_id"), "source_id": source}
            )
        out[source].append(row)
    return out


def _validate_real(row):
    if (
        row.get("source_kind") != "real"
        or row.get("annotation_method") != "machine"
        or row.get("label_nature") != "machine_generated"
        or row.get("fictif") is not False
    ):
        _refuse("real_source_metadata_mismatch", row.get("pair_id"))
    if row.get("specification_sha256") != SPEC_SHA:
        _refuse("real_specification_sha_mismatch", row.get("pair_id"))
    if row.get("fonction") not in ROLES or row.get("source_id") != "reel_ia":
        _refuse("real_role_or_source_invalid", row.get("pair_id"))
    expected_template = {
        "extract": "reel_ia::real-extract-v1.3",
        "mh": "reel_ia::real-mh-v1.3",
        "nh": "reel_ia::real-nh-v1.3",
        "rerank": "reel_ia::real-rerank-v1.3",
    }.get(row.get("fonction"))
    if row.get("template_id") != expected_template:
        _refuse("real_template_unrecognized", row.get("pair_id"))
    for field in (
        "candidate_id",
        "cv_id",
        "offer_id",
        "mission_id",
        "template_id",
        "reponse_id",
    ):
        if not isinstance(row.get(field), str) or not row[field].startswith(
            "reel_ia::"
        ):
            _refuse(
                "real_identifier_namespace_mismatch",
                {"pair_id": row.get("pair_id"), "field": field},
            )
    if (
        not isinstance(row.get("provenance"), dict)
        or row["provenance"].get("source_kind") != "real"
        or row["provenance"].get("human_validated") is not False
    ):
        _refuse("real_provenance_missing", row.get("pair_id"))
    assembler_errors = A.validate_row(
        {k: v for k, v in row.items() if k not in A.RESERVED_METADATA},
        SPEC,
        SPEC_SHA,
        "model",
        "real",
    )
    if assembler_errors:
        _refuse(
            "real_row_schema_or_coherence_invalid",
            {"pair_id": row.get("pair_id"), "errors": assembler_errors},
        )
    try:
        P.verifier_contrat(row)
        msgs = P.valider_messages(row)
        if row["provenance"].get("response_sha256") != sha256(
            msgs[-1]["content"].encode()
        ):
            _refuse("real_response_not_bound_to_annotation", row.get("pair_id"))
        response = K.lire_json_strict(msgs[-1]["content"])
        schema = SPEC["fonctions"][row["fonction"]]["reponse"]["schema"]
        errors = K.erreurs_schema(response, schema, "response")
        if errors or K.serialiser(response, schema) != msgs[-1]["content"]:
            _refuse(
                "real_response_schema_invalid",
                {"pair_id": row.get("pair_id"), "errors": errors},
            )
        if row["fonction"] in {"mh", "nh", "rerank"}:
            cv_json = K.lire_json_strict(row["cv_text"])
            if not isinstance(cv_json, dict):
                _refuse("real_cv_json_missing", row.get("pair_id"))
            inputs = {
                "cv_json": cv_json,
                "offer_json": K.lire_json_strict(row["offer_text"]),
            }
            if row["provenance"].get("input_sha256") != sha256(_json_bytes(inputs)):
                _refuse(
                    "real_matching_input_not_bound_to_annotation", row.get("pair_id")
                )
            evidence = []

            def collect(obj):
                if isinstance(obj, dict):
                    if isinstance(obj.get("verbatim"), str) and isinstance(
                        obj.get("json_path"), str
                    ):
                        evidence.append(obj)
                    for value in obj.values():
                        collect(value)
                elif isinstance(obj, list):
                    for value in obj:
                        collect(value)

            collect(response)
            if row["fonction"] == "rerank":
                if not evidence or any(
                    K.ancrage_au_chemin(item, cv_json).get("ok") is not True
                    for item in evidence
                ):
                    _refuse("real_evidence_not_anchored", row.get("pair_id"))
                for item in response.get("evidence_map", []):
                    section = item.get("section")
                    claim = item.get("claim")
                    claim_norm = lambda text: " ".join(K.nfkc(text).casefold().split())
                    if (
                        section not in response.get("reasoning", {})
                        or not isinstance(claim, str)
                        or claim_norm(claim)
                        not in claim_norm(response["reasoning"][section])
                    ):
                        _refuse("real_evidence_claim_unbound", row.get("pair_id"))
            else:
                key = "must_have" if row["fonction"] == "mh" else "nice_to_have"
                for item in response[key]:
                    positive = (
                        item.get("satisfied") is True
                        if key == "must_have"
                        else item.get("score", 0) > 0
                    )
                    if positive and not item.get("evidence"):
                        _refuse("real_positive_without_evidence", row.get("pair_id"))
                    if any(
                        K.ancrage_au_chemin(ev, cv_json).get("ok") is not True
                        for ev in item.get("evidence", [])
                    ):
                        _refuse("real_evidence_not_anchored", row.get("pair_id"))
        elif row["provenance"].get("input_sha256") != sha256(row["cv_text"].encode()):
            _refuse("real_extract_input_not_bound_to_annotation", row.get("pair_id"))
    except P.Refus:
        raise
    except Exception as exc:
        _refuse(
            "real_row_contract_invalid",
            {"pair_id": row.get("pair_id"), "error": str(exc)},
        )


def _visible_row(row, split):
    if row.get("source_id") == "reel_ia":
        _validate_real(row)
        return row
    return SU._visible_row(row, split)


def _check_counts(splits, config):
    for split, rows in splits.items():
        by = _source_rows(rows)
        for source, sr in by.items():
            counts = Counter(r.get("fonction") for r in sr)
            actual = {role: counts.get(role, 0) for role in ROLES}
            if actual != config["expected_counts"][split][source]:
                _refuse(
                    "composition_source_role_mismatch",
                    {"split": split, "source": source, "actual": actual},
                )
            if source != "reel_ia":
                expected = SU.EXPECTED[split].get(source)
                if expected is not None and actual != expected:
                    _refuse(
                        "legacy_source_role_mismatch",
                        {"split": split, "source": source},
                    )


def _audit(splits, config):
    _check_counts(splits, config)
    identity_splits = {
        k: {} for k in ("candidate_id", "cv_id", "offer_id", "mission_id")
    }
    pairs, responses = set(), set()
    real_lanes = {}
    cv_sets, templates, per_source = {}, {}, {}
    for split, rows in splits.items():
        cv_sets[split], templates[split], per_source[split] = {}, {}, {}
        for source, sr in _source_rows(rows).items():
            if (
                source == "vision_1000"
                and sr
                and {r["template_id"] for r in sr} != set(SU.VISION_TEMPLATES)
            ):
                _refuse("vision_shared_templates_incomplete", split)
            per_source[split][source] = {
                "rows": len(sr),
                "roles": dict(Counter(r["fonction"] for r in sr)),
            }
            templates[split][source] = sorted({r["template_id"] for r in sr})
            for row in sr:
                if source == "reel_ia":
                    real_lanes.setdefault(row["candidate_id"], set()).add(
                        "extract" if row["fonction"] == "extract" else "matching"
                    )
                if row["pair_id"] in pairs or row["reponse_id"] in responses:
                    _refuse("pair_or_response_duplicate", row.get("pair_id"))
                pairs.add(row["pair_id"])
                responses.add(row["reponse_id"])
                for field, owners in identity_splits.items():
                    val = row.get(field)
                    if not isinstance(val, str) or not val.strip():
                        _refuse(
                            "identity_missing",
                            {"field": field, "pair": row.get("pair_id")},
                        )
                    owners.setdefault(val, set()).add(split)
                cv_sets[split][(source, row["cv_id"])] = A.sha256(
                    A.canonical_text(row["cv_text"]).encode()
                )
    conflicts = {
        field: [v for v, s in owners.items() if len(s) > 1]
        for field, owners in identity_splits.items()
    }
    if any(conflicts.values()):
        _refuse("identity_inter_split", {k: v[:5] for k, v in conflicts.items() if v})
    if any(len(lanes) > 1 for lanes in real_lanes.values()):
        _refuse("real_extract_matching_candidate_lane_overlap")
    if "test" in splits:
        extracts = {
            K.json_canonique(K.lire_json_strict(r["messages"][-1]["content"]))
            for r in splits["test"]
            if r["fonction"] == "extract"
        }
        matching = {
            K.json_canonique(K.lire_json_strict(r["cv_text"]))
            for r in splits["test"]
            if r["fonction"] != "extract"
        }
        if extracts & matching:
            _refuse("test_extract_reference_present_in_matching_input")
    overlaps = {}
    names = list(splits)
    cv_shingles = {s: [] for s in splits}
    for split, rows in splits.items():
        seen_cvs = set()
        for row in rows:
            marker = (row["source_id"], row["cv_id"])
            if marker not in seen_cvs:
                seen_cvs.add(marker)
                cv_shingles[split].append(P.fragments(row["cv_text"]))
    for i, left in enumerate(names):
        for right in names[i + 1 :]:
            overlap = set(cv_sets[left].values()) & set(cv_sets[right].values())
            overlaps[left + "|" + right] = len(overlap)
            if overlap:
                _refuse(
                    "cv_exact_overlap_inter_split", {left: right, "count": len(overlap)}
                )
            near = sum(
                1
                for a in cv_shingles[left]
                for b in cv_shingles[right]
                if a and b and len(a & b) / len(a | b) >= P.SEUIL_QUASI_DOUBLON
            )
            if near:
                _refuse("cv_near_duplicate_inter_split", {left: right, "count": near})
            for source in SOURCES:
                a = set(templates[left].get(source, []))
                b = set(templates[right].get(source, []))
                if source == V44 and a & b:
                    _refuse("v44_template_inter_split", left + "|" + right)
                if (
                    source != V44
                    and not a <= set(SHARED_TEMPLATES)
                    or source != V44
                    and not b <= set(SHARED_TEMPLATES)
                ):
                    _refuse("template_not_declared", source)
    # Content gate includes exact/near CV duplicates and document-to-prompt inclusion.
    content = P.audit_contenu(splits)
    if content.get("propre") is not True:
        _refuse("cross_split_content_overlap", content)
    return {
        "politique": POLITIQUE,
        "tailles": {s: len(r) for s, r in splits.items()},
        "par_source": per_source,
        "separations": {
            "candidate_cv_offer_mission": "disjoint_verified",
            "cv_exact_content_cross_split": overlaps,
        },
        "templates": {
            "values_by_split": templates,
            "declared_shared_templates": list(SHARED_TEMPLATES),
            "v44_disjoint_required": True,
            "shared_template_ids_are_not_claimed_disjoint": True,
        },
        "content_audit": content,
    }


def _inputs(rows):
    entries, details = [], []
    for row in rows:
        msgs = P.valider_messages(row)[:-1]
        entries.append(
            {
                "pair_id": row["pair_id"],
                "fonction": row["fonction"],
                "source_id": row["source_id"],
                "messages": msgs,
            }
        )
        details.append(
            {
                "pair_id": row["pair_id"],
                "source_id": row["source_id"],
                "fonction": row["fonction"],
                "input_sha256": sha256(_json_bytes(msgs)),
                "user_sha256": sha256(msgs[-1]["content"].encode()),
                "group_ids": {
                    k: P.empreinte_cle(k, row[k])
                    for k in (
                        "candidate_id",
                        "cv_id",
                        "offer_id",
                        "mission_id",
                        "template_id",
                    )
                },
                "cv_content_sha256": A.sha256(
                    A.canonical_text(row["cv_text"]).encode("utf-8")
                ),
                "shingles": {
                    "prompt": sorted(
                        P.fragments("\n".join(m["content"] for m in msgs))
                    ),
                    "documents": [
                        {"field": k, "hashes": sorted(P.fragments(v))}
                        for k, v in P.documents(row)
                    ],
                },
            }
        )
    counts = {
        source: {
            role: sum(r["source_id"] == source and r["fonction"] == role for r in rows)
            for role in ROLES
        }
        for source in SOURCES
    }
    return entries, {
        "politique": POLITIQUE,
        "taille": len(rows),
        "inputs": details,
        "counts": counts,
        "groupids": [
            {
                "pair_id": d["pair_id"],
                **d["group_ids"],
                "cv_content_sha256": d["cv_content_sha256"],
            }
            for d in details
        ],
        "hashedshingles": [{"pair_id": d["pair_id"], **d["shingles"]} for d in details],
    }


def sceller(
    train: Path,
    validation: Path,
    test: Path,
    sortie: Path,
    entrees: Path,
    expected_config: Path = CONFIG_PATH,
) -> dict:
    config, config_sha = _load_config(expected_config)
    splits, digests = {}, {}
    for split, path in (("train", train), ("validation", validation), ("test", test)):
        splits[split], digests[split] = _read(path)
        for row in splits[split]:
            _visible_row(row, split)
    _check_counts(splits, config)
    P.controler_structure(splits)
    audit = _audit(splits, config)
    audit["fichiers_sha256"] = {k: v for k, v in digests.items() if k != "test"}
    audit["composition_sha256"] = config_sha
    audit["sourcewise_manifests"] = {
        s: {sid: P.manifest_hash(rows) for sid, rows in _source_rows(splits[s]).items()}
        for s in ("train", "validation")
    }
    entries, fp = _inputs(splits["test"])
    entry_bytes = b"".join(
        json.dumps(
            e, ensure_ascii=True, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
        + b"\n"
        for e in entries
    )
    fp["inputs_sha256"] = sha256(entry_bytes)
    fp["composition_sha256"] = config_sha
    tools = tools_hashes()
    out, inp = Path(sortie), Path(entrees)
    if out.exists() or inp.exists():
        raise P.Refus(
            P.REFUS_ENVIRONNEMENT,
            "output_exists",
            {"out": str(out), "inputs": str(inp)},
        )
    out.mkdir(parents=True)
    inp.mkdir(parents=True)
    audit_bytes = json.dumps(
        audit, ensure_ascii=False, sort_keys=True, indent=2
    ).encode()
    fp_bytes = json.dumps(fp, ensure_ascii=False, sort_keys=True, indent=2).encode()
    (out / "audit.json").write_bytes(audit_bytes)
    (out / "empreintes_test.json").write_bytes(fp_bytes)
    (inp / "entrees_test.jsonl").write_bytes(entry_bytes)
    seal = {
        "politique": POLITIQUE,
        "contract_version": P.CONTRAT_VERSION,
        "outils_sha256": tools,
        "composition_config_sha256": config_sha,
        "composition": config,
        "specification_reelle_sha256": SPEC_SHA,
        "input_files_sha256": {k: digests[k] for k in ("train", "validation")},
        "sourcewise_manifests": audit["sourcewise_manifests"],
        "sizes": {s: len(rows) for s, rows in splits.items()},
        "audit_sha256": sha256(audit_bytes),
        "empreintes_test_sha256": sha256(fp_bytes),
        "test_inputs_sha256": sha256(entry_bytes),
        "templates_policy": audit["templates"],
    }
    seal_bytes = json.dumps(seal, ensure_ascii=False, sort_keys=True, indent=2).encode()
    (out / "scellement.json").write_bytes(seal_bytes)
    (inp / "entrees_test.json").write_text(
        json.dumps(
            {
                "policy": POLITIQUE,
                "seal_sha256": sha256(seal_bytes),
                "inputs_sha256": sha256(entry_bytes),
                "size": len(entries),
                "lines": fp["inputs"],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return seal


def lier(
    train: Path,
    validation: Path,
    audit_json: Path,
    empreintes_test: Path,
    scellement: Path,
    tailles_attendues: Mapping[str, int] | None = None,
):
    tr, sha_tr = _read(train)
    va, sha_va = _read(validation)
    au = json.loads(Path(audit_json).read_text())
    fp = json.loads(Path(empreintes_test).read_text())
    sc = json.loads(Path(scellement).read_text())

    def req(ok, reason, detail=None):
        if not ok:
            _refuse(reason, detail)

    req(
        sc.get("politique") == au.get("politique") == fp.get("politique") == POLITIQUE,
        "policy_mismatch",
    )
    req(sc.get("outils_sha256") == tools_hashes(), "sealing_tools_changed")
    req(
        sc.get("input_files_sha256") == {"train": sha_tr, "validation": sha_va},
        "training_bytes_changed",
    )
    req(
        sc.get("audit_sha256") == P.sha256_fichier(audit_json)
        and sc.get("empreintes_test_sha256") == P.sha256_fichier(empreintes_test),
        "seal_artifacts_changed",
    )
    req(
        sc.get("composition_config_sha256")
        == sha256(_json_bytes(sc.get("composition"))),
        "composition_config_changed",
    )
    config, config_sha = _load_config(CONFIG_PATH)
    req(config_sha == sc.get("composition_config_sha256"), "frozen_composition_changed")
    req(sc.get("specification_reelle_sha256") == SPEC_SHA, "real_spec_changed")
    req(
        {"train": len(tr), "validation": len(va), "test": fp.get("taille")}
        == sc.get("sizes"),
        "sealed_sizes_changed",
    )
    if tailles_attendues is not None:
        req(dict(tailles_attendues) == sc["sizes"], "caller_sizes_mismatch")
    for s, rows in (("train", tr), ("validation", va)):
        for r in rows:
            _visible_row(r, s)
    _check_counts({"train": tr, "validation": va}, config)
    manifests = {
        s: {sid: P.manifest_hash(rs) for sid, rs in _source_rows(rows).items()}
        for s, rows in (("train", tr), ("validation", va))
    }
    req(manifests == sc.get("sourcewise_manifests"), "sourcewise_manifests_changed")
    current = _audit({"train": tr, "validation": va}, config)
    req(
        current["separations"]["cv_exact_content_cross_split"]
        == {"train|validation": 0},
        "train_validation_overlap",
    )
    test_inputs = fp.get("inputs", [])
    trva = tr + va
    for f in ("candidate_id", "cv_id", "offer_id", "mission_id"):
        train_values = {P.empreinte_cle(f, r[f]) for r in trva}
        if train_values & {e.get("group_ids", {}).get(f) for e in test_inputs}:
            _refuse("test_group_overlap", f)
    if {r["pair_id"] for r in trva} & {e.get("pair_id") for e in test_inputs}:
        _refuse("test_pair_overlap")
    train_cv_hashes = {
        A.sha256(A.canonical_text(r["cv_text"]).encode("utf-8")) for r in trva
    }
    test_cv_hashes = {e.get("cv_content_sha256") for e in fp.get("groupids", [])}
    if train_cv_hashes & test_cv_hashes:
        _refuse("test_cv_exact_content_overlap")
    train_cv = []
    seen = set()
    for r in trva:
        key = (r["source_id"], r["cv_id"])
        if key not in seen:
            seen.add(key)
            train_cv.append(P.fragments(r["cv_text"]))
    test_cv = [
        set(x.get("hashes", []))
        for e in fp.get("hashedshingles", [])
        for x in e.get("documents", [])
        if x.get("field") == "cv_text"
    ]
    if any(
        a and b and len(a & b) / len(a | b) >= P.SEUIL_QUASI_DOUBLON
        for a in train_cv
        for b in test_cv
    ):
        _refuse("test_cv_near_duplicate")
    test_prompts = [
        (e["pair_id"], set(e.get("prompt", []))) for e in fp.get("hashedshingles", [])
    ]
    test_docs = [
        ((e["pair_id"], d["field"]), set(d.get("hashes", [])))
        for e in fp.get("hashedshingles", [])
        for d in e.get("documents", [])
    ]
    overlaps = P.inclusions(test_docs, P._textes(trva)) + P.inclusions(
        P._docs(trva), test_prompts
    )
    if overlaps:
        _refuse("test_document_input_inclusion", overlaps[:10])
    for source in SOURCES:
        counts = {
            role: sum(
                x.get("source_id") == source and x.get("fonction") == role
                for x in test_inputs
            )
            for role in ROLES
        }
        if counts != config["expected_counts"]["test"][source]:
            _refuse("test_counts_mismatch", source)
    # Test templates are hashed in the input-only fingerprint and compared without exposing IDs.
    for source in SOURCES:
        test_templates = {
            x["template_id"]
            for x in fp.get("groupids", [])
            if x.get("pair_id") in {e.get("pair_id") for e in test_inputs}
        }
        if source == V44:
            train_templates = {
                P.empreinte_cle("template_id", r["template_id"])
                for r in trva
                if r["source_id"] == V44
            }
            if train_templates & test_templates:
                _refuse("test_v44_template_overlap")
    return (
        tr,
        va,
        {
            "controles": [
                "policy",
                "tools",
                "composition",
                "train_files",
                "source_role_counts",
                "group_ids",
                "input_fingerprints",
            ],
            "politique": POLITIQUE,
            "fichiers_sha256": {"train": sha_tr, "validation": sha_va},
            "audit_sha256": P.sha256_fichier(audit_json),
            "empreintes_test_sha256": P.sha256_fichier(empreintes_test),
            "scellement_sha256": P.sha256_fichier(scellement),
            "composition_sha256": config_sha,
            "real_specification_sha256": SPEC_SHA,
            "sourcewise_manifests": sc.get("sourcewise_manifests"),
            "sizes": sc["sizes"],
        },
    )


def _consignes(rows):
    import jeu_scelle as J

    return J.consignes(rows)


def verifier_jeu(
    dossier: Path, avec_test: bool = False, consigne: str | None = None
) -> dict:
    d = Path(dossier)
    if not avec_test and (d / "test.jsonl").exists():
        _refuse("test_full_present_on_pod")
    sc = json.loads((d / "scelle/scellement.json").read_text())
    if sc.get("politique") != POLITIQUE or sc.get("outils_sha256") != tools_hashes():
        _refuse("policy_or_tools_mismatch")
    au_path, fp_path = d / "scelle/audit.json", d / "scelle/empreintes_test.json"
    if P.sha256_fichier(au_path) != sc.get("audit_sha256") or P.sha256_fichier(
        fp_path
    ) != sc.get("empreintes_test_sha256"):
        _refuse("audit_or_fingerprint_changed")
    _config, config_sha = _load_config(CONFIG_PATH)
    if (
        config_sha != sc.get("composition_config_sha256")
        or sc.get("specification_reelle_sha256") != SPEC_SHA
    ):
        _refuse("frozen_composition_or_spec_changed")
    names = ["train", "validation"] + (["test"] if avec_test else [])
    rows = {}
    for s in names:
        rows[s], digest = _read(d / f"{s}.jsonl")
        if s != "test" and digest != sc["input_files_sha256"].get(s):
            _refuse("training_bytes_changed", s)
        for r in rows[s]:
            _visible_row(r, s)
    au = json.loads(au_path.read_text())
    fp = json.loads(fp_path.read_text())
    if au.get("politique") != POLITIQUE or fp.get("politique") != POLITIQUE:
        _refuse("metadata_policy_mismatch")
    if avec_test:
        entries, expected = _inputs(rows["test"])
        if expected["inputs"] != fp.get("inputs"):
            _refuse("test_input_metadata_mismatch")
        _audit(rows, _config)
    lier(
        d / "train.jsonl",
        d / "validation.jsonl",
        au_path,
        fp_path,
        d / "scelle/scellement.json",
    )
    report = {
        "controles": [
            "policy",
            "tools",
            "composition",
            "train_val_files",
            "test_inputs_only",
        ],
        "politique": POLITIQUE,
        "tailles": {s: len(v) for s, v in rows.items()},
        "lignes": rows,
        "consignes": _consignes(rows),
    }
    if consigne is not None and report["consignes"]["sha256"] != consigne:
        _refuse("consigne_mismatch")
    return report


def verifier_entrees(entrees: Path, scellement_dir: Path):
    d = Path(entrees)
    sd = Path(scellement_dir)
    if sorted(p.name for p in d.iterdir()) != [
        "entrees_test.json",
        "entrees_test.jsonl",
    ]:
        _refuse("unexpected_input_files")
    sc = json.loads((sd / "scellement.json").read_text())
    fp = json.loads((sd / "empreintes_test.json").read_text())
    if sc.get("politique") != POLITIQUE or sc.get("outils_sha256") != tools_hashes():
        _refuse("policy_or_tools_mismatch")
    _config, config_sha = _load_config(CONFIG_PATH)
    if (
        config_sha != sc.get("composition_config_sha256")
        or sc.get("specification_reelle_sha256") != SPEC_SHA
    ):
        _refuse("frozen_composition_or_spec_changed")
    if P.sha256_fichier(sd / "empreintes_test.json") != sc.get(
        "empreintes_test_sha256"
    ):
        _refuse("test_fingerprints_changed")
    entries = [
        json.loads(line)
        for line in (d / "entrees_test.jsonl").read_text().splitlines()
        if line.strip()
    ]
    manifest = json.loads((d / "entrees_test.json").read_text())
    digest = P.sha256_fichier(d / "entrees_test.jsonl")
    seal_sha = P.sha256_fichier(sd / "scellement.json")
    if (
        manifest.get("seal_sha256") != seal_sha
        or manifest.get("inputs_sha256") != digest
        or digest != sc.get("test_inputs_sha256")
    ):
        _refuse("input_manifest_mismatch")
    expected = fp.get("inputs", [])
    if len(entries) != len(expected) or manifest.get("size") != len(expected):
        _refuse("input_count_mismatch")
    if manifest.get("policy") != POLITIQUE or manifest.get("lines") != expected:
        _refuse("input_manifest_lines_changed")
    seen = set()
    counts = {s: {r: 0 for r in ROLES} for s in SOURCES}
    for e, meta in zip(entries, expected):
        if (
            set(e) != {"pair_id", "fonction", "source_id", "messages"}
            or e["pair_id"] != meta["pair_id"]
            or e["source_id"] != meta["source_id"]
            or e["fonction"] != meta["fonction"]
            or sha256(_json_bytes(e["messages"])) != meta["input_sha256"]
        ):
            _refuse("test_input_changed_or_metadata_mismatch", e.get("pair_id"))
        if (
            e["pair_id"] in seen
            or e["source_id"] not in SOURCES
            or e["fonction"] not in ROLES
        ):
            _refuse("test_duplicate_or_invalid_role_source")
        seen.add(e["pair_id"])
        counts[e["source_id"]][e["fonction"]] += 1
        if (
            not isinstance(e["messages"], list)
            or [m.get("role") for m in e["messages"] if isinstance(m, dict)]
            not in (["user"], ["system", "user"])
            or any(
                not isinstance(m, dict)
                or set(m) != {"role", "content"}
                or not isinstance(m.get("content"), str)
                or not m["content"].strip()
                for m in e["messages"]
            )
        ):
            _refuse("answer_present_or_input_shape_invalid")
    if counts != _config.get("expected_counts", {}).get("test"):
        _refuse("test_inputs_composition_mismatch")
    return entries, {
        "controles": ["policy", "seal", "input_bytes", "input_lines", "no_answers"],
        "politique": POLITIQUE,
        "taille": len(entries),
        "fichiers_sha256": {"entrees": digest},
    }


if __name__ == "__main__":
    raise SystemExit(
        "Use sceller() from the launcher; composition must be explicitly frozen."
    )
