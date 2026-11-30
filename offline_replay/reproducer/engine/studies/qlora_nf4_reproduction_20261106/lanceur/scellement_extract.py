#!/usr/bin/env python3
"""Sealing and binding of an exploratory Extract set: policy « extract_exploratoire_v1 ».

The strict path of protocole.py (sceller, lier, POLITIQUE_STRICTE, GROUP_KEYS) is not changed and
still refuses these rows: they have no candidate, offer, mission or historical template key, and
their layout templates are shared by the three splits. This path is separate and says so in every
file it writes (« politique »). Nothing is invented to satisfy the historical checks: no offer,
mission or template identifier is made up, and the templates are declared shared, never presented
as separated (Codex, AVIS_MAPPING.txt, 8 November 2026).

Each row must have:
  - « fonction » equal to « extract » and no offer (« offer_text » absent or null);
  - the row contract v2 of protocole.verifier_contrat (one <CV_DATA> block equal to cv_text, no
    <JOB_OFFER> block, no stray tag), a pair_id unique across the three splits;
  - the three binding keys written by the pilot's adapter (paires/adaptateur_vision/contrat_pilote.py,
    CLES_DE_LIAISON): « profil_id » (the source sample_id), « groupe_profil_id » (its profile group),
    « gabarit_id » (the source template_id, unrenamed); none of protocole.GROUP_KEYS;
  - when it carries « jeu_propose », the split it is in.
Checks over the three pairs of splits:
  - profiles and profile groups disjoint, verified (status disjoint_verified, as in the strict audit);
  - no near duplicate of cv_text (threshold 0.8) and the same content audit as the strict path
    (protocole.audit_contenu: identical user messages or conversations, near duplicates of the
    effective content at 0.8, inclusions), clean;
  - layout templates: status « partage_declare », with the templates of each split and those
    shared; never a separation;
  - historical keys (candidate, offer, mission, template): « non_applicable », absent from every row.
Sealing writes, in a new folder: audit.json, empreintes_test.json and scellement.json (policy,
contract version, tools including this file), and in a second new folder the test INPUTS
(entrees_test.jsonl: each test row without its answer, {"pair_id", "messages": [system?, user]})
with their manifest (entrees_test.json, same format as jeu_scelle.py entrees). The inputs file
SHA-256 and the per-row fingerprints of the prompts (jeu_scelle.empreinte_entree) are written in
scellement.json. Binding (lier_extract) has the semantics of protocole.lier: the launcher trains on
the lists it returns and never reopens the paths.

  python3 -I -B scellement_extract.py sceller --train T --validation V --test X --sortie SCELLE --entrees ENTREES
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import sys
from itertools import combinations
from pathlib import Path
from typing import Any, Mapping

sys.path.insert(0, str(Path(__file__).resolve().parent))
import protocole as P  # noqa: E402
from brainhr_plus import splits as S  # noqa: E402  (protocole put the research root on sys.path)

POLITIQUE = "extract_exploratoire_v1"
FONCTION = "extract"
CLES_LIAISON = ("profil_id", "groupe_profil_id", "gabarit_id")
CLES_SEPAREES = ("profil_id", "groupe_profil_id")
CLE_PARTAGEE = "gabarit_id"
PARTAGE_DECLARE = "partage_declare"
NON_APPLICABLE = "non_applicable"
CLES_EMPREINTE = ("pair_id",) + CLES_SEPAREES
OUTILS = {**P.OUTILS, "lanceur/scellement_extract.py": Path(__file__).resolve()}
FICHIER_ENTREES, MANIFESTE_ENTREES = "entrees_test.jsonl", "entrees_test.json"


def outils_sha256() -> dict:
    return {nom: P.sha256_fichier(p) for nom, p in OUTILS.items()}


def empreinte_entree(messages: list) -> str:
    """SHA-256 of an input's messages, canonical JSON: the same function as jeu_scelle.py."""
    return hashlib.sha256(json.dumps(messages, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def entree_de(ligne: Mapping[str, Any]) -> dict:
    """A test row without its answer: pair_id and the messages up to the user message."""
    return {"pair_id": ligne["pair_id"], "messages": P.valider_messages(ligne)[:-1]}


def verifier_ligne(ligne: Mapping[str, Any], jeu: str) -> None:
    pid = ligne.get("pair_id")
    if ligne.get("fonction") != FONCTION:
        raise P.Refus(P.REFUS_DONNEES, "fonction_autre_que_extract", {"pair_id": pid, "fonction": ligne.get("fonction")})
    if ligne.get("offer_text") is not None:
        raise P.Refus(P.REFUS_DONNEES, "offre_dans_une_ligne_extract", pid)
    historiques = sorted(k for k in P.GROUP_KEYS if k in ligne)
    if historiques:
        raise P.Refus(P.REFUS_DONNEES, "cle_historique_dans_une_ligne_extract", {"pair_id": pid, "cles": historiques})
    for cle in CLES_LIAISON:
        v = ligne.get(cle)
        if not isinstance(v, str) or not v.strip():
            raise P.Refus(P.REFUS_DONNEES, f"{cle}_absent", pid)
    if "jeu_propose" in ligne and ligne["jeu_propose"] != jeu:
        raise P.Refus(P.REFUS_DONNEES, "jeu_propose_different_du_fichier", {"pair_id": pid, "jeu_propose": ligne["jeu_propose"], "fichier": jeu})
    P.verifier_contrat(ligne)


def controler_structure(splits: Mapping[str, list]) -> dict:
    """The Extract row rules (contract included), then protocole.controler_structure (unique pair_id)."""
    for nom, lignes in splits.items():
        for ligne in lignes:
            verifier_ligne(ligne, nom)
    return P.controler_structure(splits)


def audit(splits: Mapping[str, list]) -> dict:
    """The Extract audit of the given splits (every pair); « propre » only when every required
    separation is verified and the content audit is clean."""
    rapport: dict = {"politique": POLITIQUE, "contrat_version": P.CONTRAT_VERSION, "sizes": {n: len(l) for n, l in splits.items()},
                     "checks": {}, "near_duplicates": {}, "gabarits": {}, "violations": [],
                     "cles_historiques": {k: NON_APPLICABLE for k in P.GROUP_KEYS},
                     "texte": ("profils et groupes de profils séparés, vérifiés ; gabarits de mise en page partagés, déclarés ; "
                               "clés historiques (candidat, offre, mission, gabarit) non applicables, absentes des lignes")}
    for (na, a), (nb, b) in combinations(splits.items(), 2):
        paire = f"{na}|{nb}"
        checks = {k: S._check(a, b, k, S.REQUIRED) for k in CLES_SEPAREES}
        quasi = S.find_near_duplicates(a, b, P.SEUIL_QUASI_DOUBLON, text_key="cv_text")
        rapport["near_duplicates"][paire] = quasi
        checks["cv_text"] = {"status": S.OVERLAP_OBSERVED if quasi else S.DISJOINT_VERIFIED, "requirement": S.REQUIRED,
                             "shared_count": len(quasi), "violates_claim": bool(quasi)}
        rapport["checks"][paire] = checks
        rapport["violations"] += [{"pair": paire, "key": k, "status": c["status"]} for k, c in checks.items() if c["violates_claim"]]
        ga, gb = {l.get(CLE_PARTAGEE) for l in a}, {l.get(CLE_PARTAGEE) for l in b}
        rapport["gabarits"][paire] = {"status": PARTAGE_DECLARE, "partages": sorted(x for x in ga & gb if x)}
    rapport["gabarits_par_jeu"] = {n: sorted({l.get(CLE_PARTAGEE) for l in ls if l.get(CLE_PARTAGEE)}) for n, ls in splits.items()}
    rapport["contenu_modele"] = P.audit_contenu(splits)
    rapport["clean"] = not rapport["violations"]
    rapport["propre"] = rapport["clean"] and rapport["contenu_modele"]["propre"]
    return rapport


def empreintes(lignes: list) -> dict:
    """protocole.empreintes, on the Extract keys (pair_id, profile, profile group); the templates are
    shared by design and left out of the separation fingerprints."""
    return {"politique": POLITIQUE, "manifest_sha256": P.manifest_hash(lignes), "taille": len(lignes),
            "couverture": {k: sum(l.get(k) not in (None, "") for l in lignes) for k in CLES_EMPREINTE},
            "distincts": {k: len({l[k] for l in lignes if l.get(k) not in (None, "")}) for k in CLES_EMPREINTE},
            "cles": {k: sorted({P.empreinte_cle(k, l[k]) for l in lignes if l.get(k) not in (None, "")}) for k in CLES_EMPREINTE},
            "contenus": {"utilisateur": sorted({P.empreinte_utilisateur(l) for l in lignes}),
                         "conversation": sorted({P.empreinte_conversation(l) for l in lignes})},
            "documents": [{"champ": champ, "fragments": sorted(P.fragments(t))} for l in lignes for champ, t in P.documents(l)]}


def sceller(train: Path, validation: Path, test: Path, sortie: Path, entrees: Path) -> dict:
    """Custodian: Extract audit of the three splits, test fingerprints, test inputs, sealing record."""
    lus = {nom: P.lire_jsonl(p) for nom, p in (("train", train), ("validation", validation), ("test", test))}
    splits = {nom: l[0] for nom, l in lus.items()}
    controler_structure(splits)
    sortie, entrees = Path(sortie), Path(entrees)
    if entrees.exists():
        raise P.Refus(P.REFUS_DONNEES, "dossier_d_entrees_existant", str(entrees))
    sortie.mkdir(parents=True, exist_ok=False)
    rapport = audit(splits)
    rapport["manifest_sha256"] = {nom: P.manifest_hash(l[0]) for nom, l in lus.items()}
    rapport["fichiers_sha256"] = {nom: l[1] for nom, l in lus.items()}
    octets_audit = P._ecrire(sortie / "audit.json", rapport)
    if not rapport["propre"]:
        raise P.Refus(P.REFUS_DONNEES, "audit_extract_non_propre ; rien n'est scellé",
                      {"separations": rapport["violations"], "contenu": rapport["contenu_modele"]["paires"]})
    octets_empreintes = P._ecrire(sortie / "empreintes_test.json", empreintes(splits["test"]))
    entrees.mkdir(parents=True, exist_ok=False)
    lignes_entrees = [entree_de(l) for l in splits["test"]]
    octets_entrees = "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in lignes_entrees).encode()
    (entrees / FICHIER_ENTREES).write_bytes(octets_entrees)
    par_ligne = [{"pair_id": e["pair_id"], "entree_sha256": empreinte_entree(e["messages"])} for e in lignes_entrees]
    scellement = {
        "politique": POLITIQUE,
        "fichiers_sha256": {"train": lus["train"][1], "validation": lus["validation"][1]},
        "manifest_sha256": rapport["manifest_sha256"],
        "tailles": rapport["sizes"],
        "audit_sha256": P.sha256_octets(octets_audit),
        "empreintes_test_sha256": P.sha256_octets(octets_empreintes),
        "entrees_test": {"fichier": FICHIER_ENTREES, "sha256": P.sha256_octets(octets_entrees), "taille": len(lignes_entrees),
                         "lignes": par_ligne},
        "outils_sha256": outils_sha256(),
        "contrat_version": P.CONTRAT_VERSION,
        "date": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }
    octets_scellement = P._ecrire(sortie / "scellement.json", scellement)
    manifeste = {"politique": POLITIQUE, "scellement_sha256": P.sha256_octets(octets_scellement),
                 "test_manifest_sha256": rapport["manifest_sha256"]["test"], "test_sha256": lus["test"][1],
                 "taille": len(lignes_entrees), "entrees_sha256": P.sha256_octets(octets_entrees), "lignes": par_ligne,
                 "cree_utc": scellement["date"]}
    (entrees / MANIFESTE_ENTREES).write_text(json.dumps(manifeste, ensure_ascii=False, indent=2), encoding="utf-8")
    return scellement


def lier(train: Path, validation: Path, audit_json: Path, empreintes_test: Path, scellement: Path,
         tailles_attendues: Mapping[str, int] | None = None) -> tuple[list, list, dict]:
    """protocole.lier for an Extract sealing: the rows actually loaded, bound to the sealing and to
    the Extract audit; raise Refus otherwise. The caller trains on the returned lists."""
    tr, sha_tr, _ = P.lire_jsonl(train)
    va, sha_va, _ = P.lire_jsonl(validation)
    octets_audit, octets_emp = Path(audit_json).read_bytes(), Path(empreintes_test).read_bytes()
    sc = json.loads(Path(scellement).read_text(encoding="utf-8"))
    au, emp = json.loads(octets_audit), json.loads(octets_emp)
    controles: list = []

    def exiger(condition: bool, nom: str, details: Any = None) -> None:
        if not condition:
            raise P.Refus(P.REFUS_DONNEES, nom, details)
        controles.append(nom)

    exiger(sc.get("politique") == POLITIQUE and au.get("politique") == POLITIQUE and emp.get("politique") == POLITIQUE,
           "politique_extract_inscrite", {"scellement": sc.get("politique"), "audit": au.get("politique")})
    exiger(sc.get("outils_sha256") == outils_sha256() and sc.get("contrat_version") == P.CONTRAT_VERSION,
           "outils_identiques_au_scellement", {"scelles": sc.get("outils_sha256"), "actuels": outils_sha256()})
    exiger(sc.get("fichiers_sha256") == {"train": sha_tr, "validation": sha_va}, "fichiers_identiques_au_scellement",
           {"charges": {"train": sha_tr, "validation": sha_va}, "scelles": sc.get("fichiers_sha256")})
    exiger(P.sha256_octets(octets_audit) == sc.get("audit_sha256"), "audit_identique_au_scellement")
    exiger(P.sha256_octets(octets_emp) == sc.get("empreintes_test_sha256"), "empreintes_test_identiques_au_scellement")
    recalc = {"train": P.manifest_hash(tr), "validation": P.manifest_hash(va)}
    for nom in ("train", "validation"):
        exiger(recalc[nom] == au["manifest_sha256"].get(nom) == sc["manifest_sha256"].get(nom),
               f"lignes_{nom}_identiques_a_l_audit", {"recalcule": recalc[nom], "audit": au["manifest_sha256"].get(nom)})
        exiger(au.get("fichiers_sha256", {}).get(nom) == sc["fichiers_sha256"][nom], f"fichier_{nom}_nomme_par_l_audit")
    exiger(au["manifest_sha256"].get("test") == emp["manifest_sha256"] == sc["manifest_sha256"].get("test"),
           "test_audite_identique_aux_empreintes")
    exiger(au["sizes"] == {"train": len(tr), "validation": len(va), "test": emp["taille"]} == sc["tailles"],
           "tailles_coherentes", au["sizes"])
    exiger(au.get("propre") is True and au.get("clean") is True and not au.get("violations"), "audit_extract_propre")
    exiger(set(au["checks"]) == set(P.PAIRES) and set(au.get("gabarits", {})) == set(P.PAIRES), "audit_des_trois_paires",
           sorted(au["checks"]))
    statuts = {f"{paire}:{cle}": c["status"] for paire, cs in au["checks"].items() for cle, c in cs.items()}
    exiger(set(cle for cs in au["checks"].values() for cle in cs) == set(CLES_SEPAREES) | {"cv_text"}
           and all(s == S.DISJOINT_VERIFIED for s in statuts.values()), "profils_groupes_et_cv_separes_verifies",
           {k: s for k, s in statuts.items() if s != S.DISJOINT_VERIFIED})
    exiger(all(g.get("status") == PARTAGE_DECLARE for g in au["gabarits"].values()), "gabarits_declares_partages")
    exiger(au.get("cles_historiques") == {k: NON_APPLICABLE for k in P.GROUP_KEYS}, "cles_historiques_non_applicables")
    exiger(not any(au["near_duplicates"].values()), "aucun_quasi_doublon_de_cv_dans_l_audit")
    cm = au.get("contenu_modele") or {}
    exiger(cm.get("contrat_version") == P.CONTRAT_VERSION and cm.get("seuil") == P.SEUIL_QUASI_DOUBLON
           and cm.get("seuil_inclusion") == P.SEUIL_INCLUSION
           and set(cm.get("paires", {})) == set(P.PAIRES) and cm.get("propre") is True
           and all(p["utilisateurs_identiques"] == p["conversations_identiques"] == p["quasi_doublons"]
                   == p.get("inclusions") == 0 for p in cm["paires"].values()),
           "contenu_effectif_audite_sans_doublon", cm.get("paires"))
    exiger(controler_structure({"train": tr, "validation": va}) == {"train": len(tr), "validation": len(va)},
           "contrat_extract_des_lignes_chargees")
    recalcule = audit({"train": tr, "validation": va})
    exiger(recalcule["propre"], "audit_train_validation_recalcule", {"separations": recalcule["violations"]})
    n = emp["taille"]
    exiger(all(emp["couverture"].get(k) == n for k in CLES_EMPREINTE) and emp["distincts"]["pair_id"] == n
           and len(emp["cles"]["pair_id"]) == n and len(emp["contenus"]["utilisateur"]) >= 1
           and len(emp["contenus"]["conversation"]) >= 1, "empreintes_test_couvrent_chaque_ligne",
           {"taille": n, "couverture": emp.get("couverture")})
    charges = empreintes(tr + va)
    communs = {k: len(set(charges["cles"][k]) & set(emp["cles"][k])) for k in CLES_EMPREINTE}
    communs.update({f"contenu_{k}": len(set(charges["contenus"][k]) & set(emp["contenus"][k])) for k in emp["contenus"]})
    exiger(not any(communs.values()), "aucune_cle_ni_contenu_commun_avec_le_test", communs)
    docs_test = emp.get("documents", [])
    exiger(sum(d["champ"] == "cv_text" for d in docs_test) == n and all(d["fragments"] for d in docs_test),
           "empreintes_test_couvrent_chaque_document", len(docs_test))
    incl = P.inclusions([((i, d["champ"]), set(d["fragments"])) for i, d in enumerate(docs_test)], P._textes(tr + va))
    exiger(not incl, "aucun_document_du_test_inclus", incl[:10])
    ent = sc.get("entrees_test") or {}
    exiger(ent.get("taille") == n and len(ent.get("lignes") or []) == n, "entrees_du_test_scellees", ent.get("taille"))
    if tailles_attendues is not None:
        reel = {"train": len(tr), "validation": len(va), "test": n}
        exiger(reel == dict(tailles_attendues), "tailles_du_protocole", {"reel": reel, "attendu": dict(tailles_attendues)})
    rapport = {"politique": POLITIQUE, "controles": controles, "fichiers_sha256": {"train": sha_tr, "validation": sha_va},
               "manifest_sha256": {**recalc, "test": emp["manifest_sha256"]},
               "audit_sha256": sc["audit_sha256"], "empreintes_test_sha256": sc["empreintes_test_sha256"],
               "scellement_sha256": P.sha256_fichier(Path(scellement)), "outils_sha256": sc["outils_sha256"],
               "contrat_version": P.CONTRAT_VERSION, "tailles": au["sizes"], "gabarits": PARTAGE_DECLARE}
    return tr, va, rapport


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sous = p.add_subparsers(dest="mode", required=True)
    s = sous.add_parser("sceller")
    for nom in ("--train", "--validation", "--test"):
        s.add_argument(nom, required=True, type=Path)
    s.add_argument("--sortie", required=True, type=Path, help="dossier du scellement, créé ici")
    s.add_argument("--entrees", required=True, type=Path, help="dossier des entrées du test, créé ici")
    args = p.parse_args()
    try:
        sc = sceller(args.train, args.validation, args.test, args.sortie, args.entrees)
    except P.Refus as r:
        print(f"REFUS {r.code} {r}", file=sys.stderr)
        return r.code
    print(json.dumps({"politique": sc["politique"], "tailles": sc["tailles"], "entrees_sha256": sc["entrees_test"]["sha256"]}))
    return P.OK


if __name__ == "__main__":
    raise SystemExit(main())
