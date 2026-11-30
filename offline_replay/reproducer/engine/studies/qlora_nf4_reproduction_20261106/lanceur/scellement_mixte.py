#!/usr/bin/env python3
"""Sealing and binding of the mixed Vision + RJDB set: policy « mixte_v1 » (one multitask run).

Register: SUBSTITUTION EXPERIMENT, exploratory. Vision rows: the frozen Extract rows of pilot A
(synthetic, generator truth, CC BY 4.0). RJDB rows: the RJDB substitution rows (synthetic, GPT-4, labels by
construction, CC BY-SA 4.0). No human annotation. Not the paper's corpus.

Each row belongs to exactly one source, recognised by its own markers, and must satisfy that source's own
row rules, unchanged:
  - Vision: scellement_extract.verifier_ligne (fonction « extract », no offer, profil_id, groupe_profil_id,
    gabarit_id, no historical key, contract v2);
  - RJDB: scellement_rjdb.verifier_ligne (tache and substitution status, offer, triplet_id, groupe_id,
    gabarit_id, no historical key, contract v2) and scellement_rjdb.verifier_triplets (two rows per triplet,
    same offer and group, two CVs).
Nothing in a row is changed. Separation keys are DERIVED for the audit, prefixed by the source so that the
two sources' identifiers can never collide: « unite » = vision:<profil_id> | rjdb:<triplet_id>, « groupe » =
vision:<groupe_profil_id> | rjdb:<groupe_id>. No key is made unique: templates (Vision layouts, the RJDB
instruction) are shared by the splits and declared so, per source (« partage_declare »); the historical keys
are « non_applicable » and absent from every row.
Checks over the three pairs of splits, both sources together:
  - units and groups disjoint, verified;
  - no near duplicate of cv_text at protocole.SEUIL_QUASI_DOUBLON (0.8), across sources too (a Vision CV
    against an RJDB CV);
  - no near duplicate of offer_text at scellement_rjdb.SEUIL_OFFRES (0.5), one offer per RJDB triplet;
  - the content audit of protocole.audit_contenu on all rows: identical user messages or conversations,
    near duplicates of the effective content, inclusions of every cv_text and offer_text in any row of the
    other split (so a Vision CV inside an RJDB row, or the reverse, is refused).
The audit records, per source and split, the row counts and the order-independent row manifest
(protocole.manifest_hash), so that the two subsets are bound separately as well as together.
Sealing writes, in a new folder: audit.json, empreintes_test.json and scellement.json, and in a second new
folder the test INPUTS of both sources (entrees_test.jsonl, {"pair_id", "messages": [system, user], "source",
"licence"}, in the test file's order) with their manifest, as scellement_extract.py and scellement_rjdb.py do.
Binding (lier) has the semantics of protocole.lier.

No answer of the test, even hashed, goes to the pod (correction of defect 2.1 of the independent RJDB review):
the test fingerprints (empreintes_test.json, sent to the pod for the non-overlap checks) hold no fingerprint
of a whole conversation — the answer of a matched RJDB CV is a constant, so such a hash gives the label back
— but only fingerprints computed from the inputs: identifiers, user messages (offer and CV), offers, and the
5-word fragments of cv_text and offer_text. The comparison of whole conversations between the three splits
is made on the Mac at sealing time (protocole.audit_contenu, in audit.json as counts only).

  python3 -I -B scellement_mixte.py sceller --train T --validation V --test X --sortie SCELLE --entrees ENTREES
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
from itertools import combinations
from pathlib import Path
from typing import Any, Mapping

sys.path.insert(0, str(Path(__file__).resolve().parent))
import protocole as P  # noqa: E402
import scellement_extract as SE  # noqa: E402
import scellement_rjdb as SR  # noqa: E402
from brainhr_plus import splits as S  # noqa: E402

POLITIQUE = "mixte_v1"
SOURCES = ("vision", "rjdb")
PARTAGE_DECLARE = "partage_declare"
NON_APPLICABLE = "non_applicable"
CLES_SEPAREES = ("unite", "groupe")
CLES_EMPREINTE = ("pair_id",) + CLES_SEPAREES
OUTILS = {**P.OUTILS, "lanceur/scellement_extract.py": Path(SE.__file__).resolve(),
          "lanceur/scellement_rjdb.py": Path(SR.__file__).resolve(), "lanceur/scellement_mixte.py": Path(__file__).resolve()}
FICHIER_ENTREES, MANIFESTE_ENTREES = SE.FICHIER_ENTREES, SE.MANIFESTE_ENTREES
empreinte_entree = SE.empreinte_entree
# Source and licence written on every test input (rights, axe 1, § 5.2): constant per source, never the label.
SOURCE_ENTREE = {
    "vision": ("Resume Parsing (Vision, Synthetic), sukhrobnurali/resume-parsing-vision ; modèle compagnon "
               "https://huggingface.co/sukhrobnurali/qwen3vl-resume-parser ; données synthétiques"),
    "rjdb": ("RJDB, Megagon Labs (Pezeshkpour et al., 2023, arXiv:2311.06383), https://github.com/megagonlabs/rjdb@5a8e7069 ; "
             "données synthétiques générées par GPT-4, étiquettes par construction")}
LICENCE_ENTREE = {"vision": "CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)",
                  "rjdb": "CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/)"}
LICENCES = {"vision": LICENCE_ENTREE["vision"], "rjdb": LICENCE_ENTREE["rjdb"],
            "texte": "aucune redistribution ; recherche privée ; données synthétiques, aucune annotation humaine"}


def entree_de(ligne: Mapping[str, Any]) -> dict:
    """A test row without its answer: pair_id, the messages up to the user message, source and licence."""
    s = source(ligne)
    return {**SE.entree_de(ligne), "source": SOURCE_ENTREE[s], "licence": LICENCE_ENTREE[s]}


def outils_sha256() -> dict:
    return {nom: P.sha256_fichier(p) for nom, p in OUTILS.items()}


def source(ligne: Mapping[str, Any]) -> str:
    """The source of a row, by its own markers; a row that is both or neither is refused."""
    est_rjdb = "tache" in ligne or ligne.get("tache") == SR.TACHE
    est_vision = "fonction" in ligne
    if est_rjdb == est_vision:
        raise P.Refus(P.REFUS_DONNEES, "source_de_ligne_indeterminee", ligne.get("pair_id"))
    return "rjdb" if est_rjdb else "vision"


def cles_derivees(ligne: Mapping[str, Any]) -> dict:
    """Separation keys for the audit, prefixed by the source; the row itself is never changed."""
    if source(ligne) == "vision":
        return {"pair_id": ligne["pair_id"], "unite": f"vision:{ligne['profil_id']}", "groupe": f"vision:{ligne['groupe_profil_id']}",
                "gabarit": f"vision:{ligne['gabarit_id']}", "cv_text": ligne["cv_text"]}
    return {"pair_id": ligne["pair_id"], "unite": f"rjdb:{ligne['triplet_id']}", "groupe": f"rjdb:{ligne['groupe_id']}",
            "gabarit": f"rjdb:{ligne['gabarit_id']}", "cv_text": ligne["cv_text"]}


def par_source(lignes: list) -> dict:
    out = {s: [] for s in SOURCES}
    for l in lignes:
        out[source(l)].append(l)
    return out


def controler_structure(splits: Mapping[str, list]) -> dict:
    """Each row by its own source's rules, the RJDB triplet structure, then unique pair_id over everything."""
    for nom, lignes in splits.items():
        ps = par_source(lignes)
        for l in ps["vision"]:
            SE.verifier_ligne(l, nom)
        for l in ps["rjdb"]:
            SR.verifier_ligne(l, nom)
        SR.verifier_triplets(nom, ps["rjdb"])
    return P.controler_structure(splits)


def composition(splits: Mapping[str, list]) -> dict:
    out = {}
    for nom, lignes in splits.items():
        ps = par_source(lignes)
        out[nom] = {s: {"lignes": len(ps[s]), "manifest_sha256": P.manifest_hash(ps[s])} for s in SOURCES}
        out[nom]["rjdb"]["triplets"] = len({l["triplet_id"] for l in ps["rjdb"]})
    return out


def audit(splits: Mapping[str, list]) -> dict:
    derivees = {n: [cles_derivees(l) for l in ls] for n, ls in splits.items()}
    rjdb = {n: par_source(ls)["rjdb"] for n, ls in splits.items()}
    rapport: dict = {"politique": POLITIQUE, "contrat_version": P.CONTRAT_VERSION, "sizes": {n: len(l) for n, l in splits.items()},
                     "composition": composition(splits), "checks": {}, "near_duplicates": {}, "offres_quasi_identiques": {},
                     "gabarits": {}, "violations": [], "seuils": {"cv_text": P.SEUIL_QUASI_DOUBLON, "offer_text": SR.SEUIL_OFFRES},
                     "cles_historiques": {k: NON_APPLICABLE for k in P.GROUP_KEYS},
                     "texte": ("unités (vision:profil, rjdb:triplet) et groupes préfixés par la source, séparés et vérifiés ; CV "
                               "quasi identiques (0,8) et offres quasi identiques (0,5) absents entre jeux, d'une source à l'autre "
                               "aussi ; gabarits partagés, déclarés, par source ; clés historiques non applicables")}
    for (na, a), (nb, b) in combinations(derivees.items(), 2):
        paire = f"{na}|{nb}"
        checks = {k: S._check(a, b, k, S.REQUIRED) for k in CLES_SEPAREES}
        quasi = S.find_near_duplicates(a, b, P.SEUIL_QUASI_DOUBLON, text_key="cv_text")
        rapport["near_duplicates"][paire] = quasi
        checks["cv_text"] = {"status": S.OVERLAP_OBSERVED if quasi else S.DISJOINT_VERIFIED, "requirement": S.REQUIRED,
                             "shared_count": len(quasi), "violates_claim": bool(quasi)}
        offres = S.find_near_duplicates(SR._offres(rjdb[na]), SR._offres(rjdb[nb]), SR.SEUIL_OFFRES, text_key="offer_text")
        rapport["offres_quasi_identiques"][paire] = offres
        checks["offer_text"] = {"status": S.OVERLAP_OBSERVED if offres else S.DISJOINT_VERIFIED, "requirement": S.REQUIRED,
                                "shared_count": len(offres), "violates_claim": bool(offres)}
        rapport["checks"][paire] = checks
        rapport["violations"] += [{"pair": paire, "key": k, "status": c["status"]} for k, c in checks.items() if c["violates_claim"]]
        ga, gb = {d["gabarit"] for d in a}, {d["gabarit"] for d in b}
        rapport["gabarits"][paire] = {"status": PARTAGE_DECLARE, "partages": sorted(ga & gb)}
    rapport["gabarits_par_jeu"] = {n: sorted({d["gabarit"] for d in ds}) for n, ds in derivees.items()}
    rapport["contenu_modele"] = P.audit_contenu(splits)
    rapport["clean"] = not rapport["violations"]
    rapport["propre"] = rapport["clean"] and rapport["contenu_modele"]["propre"]
    return rapport


def empreintes(lignes: list) -> dict:
    d = [cles_derivees(l) for l in lignes]
    return {"politique": POLITIQUE, "manifest_sha256": P.manifest_hash(lignes), "taille": len(lignes),
            "par_source": {s: len(v) for s, v in par_source(lignes).items()},
            "couverture": {k: sum(x.get(k) not in (None, "") for x in d) for k in CLES_EMPREINTE},
            "distincts": {k: len({x[k] for x in d}) for k in CLES_EMPREINTE},
            "cles": {k: sorted({P.empreinte_cle(k, x[k]) for x in d}) for k in CLES_EMPREINTE},
            # Inputs only: never a fingerprint that covers an answer (review of RJDB, defect 2.1).
            "contenus": {"utilisateur": sorted({P.empreinte_utilisateur(l) for l in lignes})},
            "offres": sorted({P.sha256_octets(l["offer_text"].encode()) for l in lignes if l.get("offer_text")}),
            "documents": [{"champ": champ, "fragments": sorted(P.fragments(t))} for l in lignes for champ, t in P.documents(l)]}


def sceller(train: Path, validation: Path, test: Path, sortie: Path, entrees: Path) -> dict:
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
        raise P.Refus(P.REFUS_DONNEES, "audit_mixte_non_propre ; rien n'est scellé",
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
        "composition": rapport["composition"],
        "audit_sha256": P.sha256_octets(octets_audit),
        "empreintes_test_sha256": P.sha256_octets(octets_empreintes),
        "entrees_test": {"fichier": FICHIER_ENTREES, "sha256": P.sha256_octets(octets_entrees), "taille": len(lignes_entrees),
                         "lignes": par_ligne},
        "outils_sha256": outils_sha256(),
        "contrat_version": P.CONTRAT_VERSION,
        "date": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"),
    }
    octets_scellement = P._ecrire(sortie / "scellement.json", scellement)
    manifeste = {"politique": POLITIQUE, "licences": LICENCES, "scellement_sha256": P.sha256_octets(octets_scellement),
                 "test_manifest_sha256": rapport["manifest_sha256"]["test"], "test_sha256": lus["test"][1],
                 "taille": len(lignes_entrees), "entrees_sha256": P.sha256_octets(octets_entrees), "lignes": par_ligne,
                 "cree_utc": scellement["date"]}
    (entrees / MANIFESTE_ENTREES).write_text(json.dumps(manifeste, ensure_ascii=False, indent=2), encoding="utf-8")
    return scellement


def lier(train: Path, validation: Path, audit_json: Path, empreintes_test: Path, scellement: Path,
         tailles_attendues: Mapping[str, int] | None = None) -> tuple[list, list, dict]:
    """protocole.lier for a mixed sealing; raise Refus otherwise. The caller trains on the returned lists."""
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
           "politique_mixte_inscrite", {"scellement": sc.get("politique"), "audit": au.get("politique")})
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
    comp = composition({"train": tr, "validation": va})
    exiger(au.get("composition", {}).get("train") == comp["train"] == sc.get("composition", {}).get("train")
           and au.get("composition", {}).get("validation") == comp["validation"] == sc.get("composition", {}).get("validation")
           and au["composition"]["test"] == sc["composition"]["test"]
           and {s: au["composition"]["test"][s]["lignes"] for s in SOURCES} == emp.get("par_source"),
           "composition_par_source_identique", {"recalculee": comp, "audit": au.get("composition")})
    exiger(au.get("propre") is True and au.get("clean") is True and not au.get("violations"), "audit_mixte_propre")
    exiger(set(au["checks"]) == set(P.PAIRES) and set(au.get("gabarits", {})) == set(P.PAIRES)
           and set(au.get("offres_quasi_identiques", {})) == set(P.PAIRES), "audit_des_trois_paires", sorted(au["checks"]))
    statuts = {f"{paire}:{cle}": c["status"] for paire, cs in au["checks"].items() for cle, c in cs.items()}
    exiger(set(cle for cs in au["checks"].values() for cle in cs) == set(CLES_SEPAREES) | {"cv_text", "offer_text"}
           and all(s == S.DISJOINT_VERIFIED for s in statuts.values()), "unites_groupes_cv_et_offres_separes_verifies",
           {k: s for k, s in statuts.items() if s != S.DISJOINT_VERIFIED})
    exiger(au.get("seuils") == {"cv_text": P.SEUIL_QUASI_DOUBLON, "offer_text": SR.SEUIL_OFFRES}, "seuils_de_l_audit")
    exiger(all(g.get("status") == PARTAGE_DECLARE for g in au["gabarits"].values()), "gabarits_declares_partages")
    exiger(au.get("cles_historiques") == {k: NON_APPLICABLE for k in P.GROUP_KEYS}, "cles_historiques_non_applicables")
    exiger(not any(au["near_duplicates"].values()) and not any(au["offres_quasi_identiques"].values()),
           "aucun_quasi_doublon_de_cv_ni_d_offre_dans_l_audit")
    cm = au.get("contenu_modele") or {}
    exiger(cm.get("contrat_version") == P.CONTRAT_VERSION and cm.get("seuil") == P.SEUIL_QUASI_DOUBLON
           and cm.get("seuil_inclusion") == P.SEUIL_INCLUSION
           and set(cm.get("paires", {})) == set(P.PAIRES) and cm.get("propre") is True
           and all(p["utilisateurs_identiques"] == p["conversations_identiques"] == p["quasi_doublons"]
                   == p.get("inclusions") == 0 for p in cm["paires"].values()),
           "contenu_effectif_audite_sans_doublon", cm.get("paires"))
    exiger(controler_structure({"train": tr, "validation": va}) == {"train": len(tr), "validation": len(va)},
           "contrat_mixte_des_lignes_chargees")
    recalcule = audit({"train": tr, "validation": va})
    exiger(recalcule["propre"], "audit_train_validation_recalcule", {"separations": recalcule["violations"]})
    n = emp["taille"]
    exiger(all(emp["couverture"].get(k) == n for k in CLES_EMPREINTE) and emp["distincts"]["pair_id"] == n
           and len(emp["cles"]["pair_id"]) == n and len(emp["contenus"]["utilisateur"]) >= 1,
           "empreintes_test_couvrent_chaque_ligne", {"taille": n, "couverture": emp.get("couverture")})
    exiger(set(emp.get("contenus", {})) == {"utilisateur"}, "empreintes_test_sans_aucune_reponse", sorted(emp.get("contenus", {})))
    charges = empreintes(tr + va)
    communs = {k: len(set(charges["cles"][k]) & set(emp["cles"][k])) for k in CLES_EMPREINTE}
    communs.update({f"contenu_{k}": len(set(charges["contenus"][k]) & set(emp["contenus"][k])) for k in emp["contenus"]})
    communs["offres_identiques"] = len(set(charges["offres"]) & set(emp.get("offres") or []))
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
               "contrat_version": P.CONTRAT_VERSION, "tailles": au["sizes"], "composition": au["composition"],
               "gabarits": PARTAGE_DECLARE}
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
    print(json.dumps({"politique": sc["politique"], "tailles": sc["tailles"], "composition": sc["composition"],
                      "entrees_sha256": sc["entrees_test"]["sha256"]}, ensure_ascii=False))
    return P.OK


if __name__ == "__main__":
    raise SystemExit(main())
