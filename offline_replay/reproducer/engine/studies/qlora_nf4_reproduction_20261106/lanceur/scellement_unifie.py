#!/usr/bin/env python3
"""Seal the source-aware 6,000-example corpus; test-side artifacts contain inputs only."""
from __future__ import annotations

import argparse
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
import protocole as P  # noqa: E402

ASSEMBLEUR = ETUDE / "runs/corpus_unifie_20261110/outils/assembler_corpus.py"
SPECIFICATION = ETUDE / "paires/specification_fonctions.json"
_spec = importlib.util.spec_from_file_location("assembler_corpus_scelle", ASSEMBLEUR)
if _spec is None or _spec.loader is None:
    raise RuntimeError("assembleur absent")
A = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = A
_spec.loader.exec_module(A)
SPEC_BYTES = SPECIFICATION.read_bytes()
SPEC_SHA256 = hashlib.sha256(SPEC_BYTES).hexdigest()
SPEC = A.K.lire_json_strict(SPEC_BYTES.decode("utf-8"))

POLITIQUE = "unifie_6000_v1"
TAILLES = {"train": 5101, "validation": 574, "test": 325}
SOURCES = ("vision_1000", "synthetique_v4_4")
ROLES = ("extract", "mh", "nh", "rerank")
VISION_TEMPLATES = ("vision_1000::classic", "vision_1000::sidebar", "vision_1000::two_column")
EXPECTED = {
    "train": {"vision_1000": {"extract": 851, "mh": 0, "nh": 0, "rerank": 0},
              "synthetique_v4_4": {"extract": 850, "mh": 1200, "nh": 1100, "rerank": 1100}},
    "validation": {"vision_1000": {"extract": 74, "mh": 0, "nh": 0, "rerank": 0},
                   "synthetique_v4_4": {"extract": 100, "mh": 140, "nh": 130, "rerank": 130}},
    "test": {"vision_1000": {"extract": 75, "mh": 0, "nh": 0, "rerank": 0},
             "synthetique_v4_4": {"extract": 50, "mh": 70, "nh": 65, "rerank": 65}},
}
OUTILS = {**P.OUTILS, "lanceur/jeu_scelle.py": HERE / "jeu_scelle.py",
          "lanceur/scellement_unifie.py": Path(__file__).resolve(),
          "runs/corpus_unifie_20261110/outils/assembler_corpus.py": ASSEMBLEUR,
          "paires/specification_fonctions.json": SPECIFICATION,
          "paires/valider_paires.py": ETUDE / "paires/valider_paires.py",
          "paires/commun.py": ETUDE / "paires/commun.py",
          "paires/separation_contenus.py": ETUDE / "paires/separation_contenus.py"}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def empreinte_messages(messages: list) -> str:
    return sha256(json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode())


def tools_hashes() -> dict:
    missing = [k for k, v in OUTILS.items() if not v.is_file()]
    if missing:
        raise P.Refus(P.REFUS_ENVIRONNEMENT, "outil_de_scellement_absent", missing)
    return {k: P.sha256_fichier(v) for k, v in OUTILS.items()}


def _read(path: Path) -> tuple[list[dict], str]:
    rows, digest, _ = P.lire_jsonl(path)
    return rows, digest


def _source_rows(rows: list[dict]) -> dict[str, list[dict]]:
    out = {s: [] for s in SOURCES}
    for r in rows:
        sid = r.get("source_id")
        if sid not in out:
            raise P.Refus(P.REFUS_DONNEES, "source_inconnue", {"pair_id": r.get("pair_id"), "source_id": sid})
        out[sid].append(r)
    return out


def _visible_row(row: dict, split: str) -> dict:
    clean = {k: v for k, v in row.items() if k not in A.RESERVED_METADATA}
    errors = A.validate_row(clean, SPEC, SPEC_SHA256, "rules", "synthetic")
    if errors:
        raise P.Refus(P.REFUS_DONNEES, "ligne_invalide_assembleur", {"pair_id": row.get("pair_id"), "erreurs": errors})
    if row.get("source_kind") != "synthetic" or row.get("annotation_method") != "rules" or row.get("label_nature") != "rule_generated":
        raise P.Refus(P.REFUS_DONNEES, "provenance_source_inattendue", row.get("pair_id"))
    if row.get("fictif") is not True:
        raise P.Refus(P.REFUS_DONNEES, "ligne_non_fictive", row.get("pair_id"))
    if row.get("fonction") not in ROLES:
        raise P.Refus(P.REFUS_DONNEES, "role_inconnu", row.get("fonction"))
    if row["source_id"] == "vision_1000" and row["fonction"] != "extract":
        raise P.Refus(P.REFUS_DONNEES, "role_vision_non_extract", row.get("pair_id"))
    if not isinstance(row.get("messages"), list) or not row["messages"]:
        raise P.Refus(P.REFUS_DONNEES, "messages_absents", row.get("pair_id"))
    for key in ("candidate_id", "cv_id", "offer_id", "mission_id", "template_id", "reponse_id"):
        if not isinstance(row.get(key), str) or not row[key].startswith(row["source_id"] + "::"):
            raise P.Refus(P.REFUS_DONNEES, "identifiant_non_namespace", {"pair_id": row.get("pair_id"), "field": key})
    return clean


def _audit(splits: Mapping[str, list[dict]]) -> dict:
    per = {}
    all_ids = {k: {} for k in ("candidate_id", "cv_id", "offer_id", "mission_id")}
    shared_templates: dict[str, dict[str, list[str]]] = {}
    raw_cv: dict[str, dict[str, str]] = {}
    pair_ids, response_ids = set(), set()
    for split, rows in splits.items():
        by_source = _source_rows(rows)
        per[split] = {}
        raw_cv[split] = {}
        for sid, sr in by_source.items():
            role_counts = dict(Counter(r["fonction"] for r in sr))
            if {r: role_counts.get(r, 0) for r in ROLES} != EXPECTED[split][sid]:
                raise P.Refus(P.REFUS_DONNEES, "composition_source_role_inattendue",
                              {"split": split, "source": sid, "actual": role_counts, "expected": EXPECTED[split][sid]})
            per[split][sid] = {"rows": len(sr), "roles": {r: role_counts.get(r, 0) for r in ROLES},
                               **({} if split == "test" else {"row_manifest_sha256": P.manifest_hash(sr)})}
            templates = sorted({r["template_id"] for r in sr})
            shared_templates.setdefault(sid, {})[split] = templates
            for r in sr:
                if r["pair_id"] in pair_ids or r["reponse_id"] in response_ids:
                    raise P.Refus(P.REFUS_DONNEES, "pair_or_response_id_duplicate", r.get("pair_id"))
                pair_ids.add(r["pair_id"])
                response_ids.add(r["reponse_id"])
                raw_cv[split][f'{sid}:{r["cv_id"]}'] = A.sha256(A.canonical_text(r["cv_text"]).encode())
                for key in all_ids:
                    value = r.get(key)
                    if not isinstance(value, str) or not value.strip():
                        raise P.Refus(P.REFUS_DONNEES, "identifiant_absent", {"pair_id": r.get("pair_id"), "field": key})
                    all_ids[key].setdefault(value, set()).add(split)
    conflicts = {k: [v for v, owners in m.items() if len(owners) > 1] for k, m in all_ids.items()}
    if any(conflicts.values()):
        raise P.Refus(P.REFUS_DONNEES, "identifiants_inter_splits", {k: v[:8] for k, v in conflicts.items() if v})
    cv_conflicts = {}
    split_names = list(splits)
    for i, left in enumerate(split_names):
      for right in split_names[i + 1:]:
        shared = set(raw_cv[left].values()) & set(raw_cv[right].values())
        cv_conflicts[f"{left}|{right}"] = len(shared)
    if any(cv_conflicts.values()):
        raise P.Refus(P.REFUS_DONNEES, "cv_exactement_duplique_inter_splits", cv_conflicts)
    vision_tpl = {s: t for s, t in shared_templates.get("vision_1000", {}).items()}
    if any(set(v) - set(VISION_TEMPLATES) for v in vision_tpl.values()):
        raise P.Refus(P.REFUS_DONNEES, "template_vision_non_declare", vision_tpl)
    if set(vision_tpl) != set(splits) or any(set(v) != set(VISION_TEMPLATES) for v in vision_tpl.values()):
        raise P.Refus(P.REFUS_DONNEES, "templates_vision_incomplets", vision_tpl)
    v44_tpl = shared_templates.get("synthetique_v4_4", {})
    split_names = list(splits)
    for i, left in enumerate(split_names):
      for right in split_names[i + 1:]:
        if set(v44_tpl.get(left, [])) & set(v44_tpl.get(right, [])):
            raise P.Refus(P.REFUS_DONNEES, "template_v44_partage_entre_splits", {left: right})
    return {"politique": POLITIQUE, "tailles": {s: len(rows) for s, rows in splits.items()},
            "par_source": per, "separations": {"candidate_cv_offer_mission": "disjoint_verified",
            "cv_exact_content_cross_split": cv_conflicts},
            "templates": {"vision_1000": {"status": "shared_declared", "values_by_split": vision_tpl,
                                             "declared_shared_values": list(VISION_TEMPLATES)},
                          "synthetique_v4_4": {"status": "disjoint_required",
                              "values_by_split": shared_templates.get("synthetique_v4_4", {})}},
            "shared_template_ids_are_not_claimed_disjoint": True}


def _test_inputs(rows: list[dict]) -> tuple[list[dict], dict]:
    inputs, lines = [], []
    for r in rows:
        messages = P.valider_messages(r)[:-1]
        e = {"pair_id": r["pair_id"], "fonction": r["fonction"], "source_id": r["source_id"], "messages": messages}
        inputs.append(e)
        lines.append({"pair_id": r["pair_id"], "source_id": r["source_id"],
                      "fonction": r["fonction"], "entree_sha256": empreinte_messages(messages),
                      "user_sha256": sha256(messages[-1]["content"].encode()),
                      "identifiants": {k: r[k] for k in ("candidate_id", "cv_id", "offer_id", "mission_id", "template_id")},
                      "prompt_fragments": sorted(P.fragments("\n".join(m["content"] for m in messages))),
                      "documents": [{"champ": field, "fragments": sorted(P.fragments(text))}
                                    for field, text in P.documents(r)]})
    # No full test-row, response, or conversation fingerprints are present.
    fp = {"politique": POLITIQUE, "taille": len(rows),
          "source_role_counts": {s: {r: sum(x["source_id"] == s and x["fonction"] == r for x in rows) for r in ROLES} for s in SOURCES},
          "inputs": lines}
    return inputs, fp


def sceller(train: Path, validation: Path, test: Path, sortie: Path, entrees: Path) -> dict:
    splits, hashes = {}, {}
    for name, path in (("train", train), ("validation", validation), ("test", test)):
        splits[name], hashes[name] = _read(path)
        for row in splits[name]:
            _visible_row(row, name)
    if {k: len(v) for k, v in splits.items()} != TAILLES:
        raise P.Refus(P.REFUS_DONNEES, "tailles_6000_inattendues", {k: len(v) for k, v in splits.items()})
    P.controler_structure(splits)
    audit = _audit(splits)
    audit["fichiers_sha256"] = {k: v for k, v in hashes.items() if k != "test"}
    audit["sourcewise_row_manifests"] = {s: {sid: v["row_manifest_sha256"] for sid, v in sources.items()
                                            if "row_manifest_sha256" in v}
                                         for s, sources in audit["par_source"].items() if s != "test"}
    inputs, fp = _test_inputs(splits["test"])
    fp_bytes = ("".join(json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n" for x in inputs)).encode()
    fp["inputs_sha256"] = sha256(fp_bytes)
    tools = tools_hashes()
    for x in audit["par_source"].values():
        if set(x) != set(SOURCES):
            raise P.Refus(P.REFUS_DONNEES, "source_manquante", list(set(SOURCES) - set(x)))
    sortie, entrees = Path(sortie), Path(entrees)
    if sortie.exists() or entrees.exists():
        raise P.Refus(P.REFUS_ENVIRONNEMENT, "sortie_existante", {"sortie": str(sortie), "entrees": str(entrees)})
    sortie.mkdir(parents=True, exist_ok=False)
    entrees.mkdir(parents=True, exist_ok=False)
    audit_bytes = json.dumps(audit, ensure_ascii=False, sort_keys=True, indent=2).encode()
    fp_bytes_json = json.dumps(fp, ensure_ascii=False, sort_keys=True, indent=2).encode()
    (sortie / "audit.json").write_bytes(audit_bytes)
    (sortie / "empreintes_test.json").write_bytes(fp_bytes_json)
    (entrees / "entrees_test.jsonl").write_bytes(fp_bytes)
    sc = {"politique": POLITIQUE, "contract_version": P.CONTRAT_VERSION, "outils_sha256": tools,
          "input_files_sha256": {"train": hashes["train"], "validation": hashes["validation"]},
          "sourcewise_manifests": audit["sourcewise_row_manifests"], "sizes": TAILLES,
          "audit_sha256": sha256(audit_bytes), "empreintes_test_sha256": sha256(fp_bytes_json),
          "test_inputs_sha256": sha256(fp_bytes), "templates_policy": audit["templates"]}
    sc_bytes = json.dumps(sc, ensure_ascii=False, sort_keys=True, indent=2).encode()
    (sortie / "scellement.json").write_bytes(sc_bytes)
    manifest = {"policy": POLITIQUE, "seal_sha256": sha256(sc_bytes), "inputs_sha256": sha256(fp_bytes),
                "size": len(inputs), "lines": fp["inputs"]}
    (entrees / "entrees_test.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return sc


def lier(train: Path, validation: Path, audit_json: Path, empreintes_test: Path, scellement: Path,
         tailles_attendues: Mapping[str, int] | None = None) -> tuple[list, list, dict]:
    tr, sha_tr = _read(train)
    va, sha_va = _read(validation)
    au = json.loads(Path(audit_json).read_text(encoding="utf-8"))
    fp = json.loads(Path(empreintes_test).read_text(encoding="utf-8"))
    sc = json.loads(Path(scellement).read_text(encoding="utf-8"))
    def require(ok: bool, reason: str, detail=None):
        if not ok:
            raise P.Refus(P.REFUS_DONNEES, reason, detail)
    require(sc.get("politique") == au.get("politique") == fp.get("politique") == POLITIQUE, "policy_mismatch")
    require(sc.get("outils_sha256") == tools_hashes(), "sealing_tools_changed")
    require(sc.get("input_files_sha256") == {"train": sha_tr, "validation": sha_va}, "training_bytes_changed")
    require(sc.get("audit_sha256") == P.sha256_fichier(audit_json), "audit_bytes_changed")
    require(sc.get("empreintes_test_sha256") == P.sha256_fichier(empreintes_test), "fingerprints_bytes_changed")
    require({"train": len(tr), "validation": len(va), "test": fp.get("taille")} == TAILLES, "sealed_sizes_changed")
    if tailles_attendues is not None:
        require(dict(tailles_attendues) == TAILLES, "caller_size_override_rejected", dict(tailles_attendues))
    for name, rows in (("train", tr), ("validation", va)):
        for row in rows:
            _visible_row(row, name)
    controles = ["policy", "tools", "train_validation_files", "sourcewise_manifests", "train_validation_structure",
                 "train_validation_content", "test_ids", "test_user_inputs", "test_group_ids",
                 "test_hashed_shingles", "test_template_policy", "fixed_source_role_counts"]
    current = {s: {sid: P.manifest_hash(rows) for sid, rows in _source_rows(rows).items()}
               for s, rows in (("train", tr), ("validation", va))}
    require(current == {s: sc["sourcewise_manifests"][s] for s in current}, "sourcewise_manifest_mismatch")
    require(_audit({"train": tr, "validation": va})["separations"]["cv_exact_content_cross_split"] == {"train|validation": 0},
            "training_split_structure_and_overlap_audit_failed")
    content_audit = P.audit_contenu({"train": tr, "validation": va})
    require(content_audit.get("propre") is True, "training_content_audit_failed", content_audit)
    train_val = tr + va
    ids = {r["pair_id"] for r in train_val}
    test_ids = {x.get("pair_id") for x in fp.get("inputs", [])}
    require(not ids & test_ids, "test_pair_ids_overlap")
    group_fields = ("candidate_id", "cv_id", "offer_id", "mission_id")
    for field in group_fields:
        train_ids = {r[field] for r in train_val}
        test_group_ids = {x.get("identifiants", {}).get(field) for x in fp.get("inputs", [])}
        require(not train_ids & test_group_ids, f"test_{field}_overlap")
    vision_test_templates = {x.get("identifiants", {}).get("template_id") for x in fp.get("inputs", [])
                             if x.get("source_id") == "vision_1000"}
    require(vision_test_templates == set(VISION_TEMPLATES), "vision_test_templates_unexpected")
    v44_train_templates = {r["template_id"] for r in train_val if r["source_id"] == "synthetique_v4_4"}
    v44_test_templates = {x.get("identifiants", {}).get("template_id") for x in fp.get("inputs", [])
                          if x.get("source_id") == "synthetique_v4_4"}
    require(not v44_train_templates & v44_test_templates, "test_v44_template_overlap")
    test_users = {x.get("user_sha256") for x in fp.get("inputs", [])}
    train_users = {P.empreinte_utilisateur(r) for r in train_val}
    require(not test_users & train_users, "test_user_inputs_overlap")
    test_prompts = [(x["pair_id"], set(x.get("prompt_fragments", []))) for x in fp.get("inputs", [])]
    test_docs = [((x["pair_id"], d["champ"]), set(d.get("fragments", [])))
                 for x in fp.get("inputs", []) for d in x.get("documents", [])]
    train_texts = P._textes(train_val)
    train_docs = P._docs(train_val)
    # Recompute the content-inclusion gate from input-only test shingles; test rows and gold are not loaded.
    cross_inclusions = P.inclusions(test_docs, train_texts) + P.inclusions(train_docs, test_prompts)
    require(not any(x["document"][1] == "cv_text" for x in cross_inclusions), "test_cv_inclusion_detected",
            len([x for x in cross_inclusions if x["document"][1] == "cv_text"]))
    require(not any(x["document"][1] == "offer_text" for x in cross_inclusions), "test_offer_inclusion_detected",
            len([x for x in cross_inclusions if x["document"][1] == "offer_text"]))
    test_cv = [set(d.get("fragments", [])) for x in fp.get("inputs", []) for d in x.get("documents", []) if d.get("champ") == "cv_text"]
    train_cv = []
    seen_cv = set()
    for r in train_val:
        marker = (r["source_id"], r["cv_id"])
        if marker not in seen_cv:
            seen_cv.add(marker)
            train_cv.append(set(P.fragments(r["cv_text"])))
    near = sum(bool(a and b and len(a & b) / len(a | b) >= P.SEUIL_QUASI_DOUBLON) for a in test_cv for b in train_cv)
    require(near == 0, "test_cv_near_duplicate_detected", near)
    return tr, va, {"controles": controles, "politique": POLITIQUE,
                    "fichiers_sha256": {"train": sha_tr, "validation": sha_va},
                    "audit_sha256": P.sha256_fichier(audit_json),
                    "empreintes_test_sha256": P.sha256_fichier(empreintes_test),
                    "scellement_sha256": P.sha256_fichier(scellement), "sizes": TAILLES,
                    "sourcewise_manifests": current}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    s = p.add_subparsers(dest="mode", required=True).add_parser("sceller")
    for a in ("train", "validation", "test"):
        s.add_argument("--" + a, required=True, type=Path)
    s.add_argument("--sortie", required=True, type=Path)
    s.add_argument("--entrees", required=True, type=Path)
    x = p.parse_args()
    try:
        result = sceller(x.train, x.validation, x.test, x.sortie, x.entrees)
    except P.Refus as e:
        print(f"REFUS {e.code} {e}", file=sys.stderr)
        return e.code
    print(json.dumps({"policy": result["politique"], "sizes": result["sizes"]}))
    return P.OK


if __name__ == "__main__":
    raise SystemExit(main())
