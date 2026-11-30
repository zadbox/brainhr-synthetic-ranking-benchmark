#!/usr/bin/env python3
"""Sealing and binding of a four-role set (Extract, MH, NH, Rerank) with the contract per CV: policy « quatre_roles_v1 ».

Register: SUBSTITUTION EXPERIMENT, exploratory. Rows: a rule-built synthetic four-role corpus with the contract per CV
of the specification IN FORCE, paires/specification_fonctions.json (Codex's complement v3 under v1.1; the v4 rebuilt by
Claude under v1.2). No human annotation, no real CV. Not the paper's corpus. One row = one answer of one role for one CV
(and its offer).

Specification: never a constant here. Its SHA-256 is read from the installed file, which is one of the sealing tools
(OUTILS, so it travels in the bundle and is bound like the code): every row must carry it, the sealing records it, the
binding refuses a specification other than the sealed one. A missing file is a refusal (code 5), never a default.

Why a policy apart from the strict path of protocole.py (sceller, lier), which is not changed: these rows carry the
four historical keys and pass every identifier separation of the strict audit; but rule-built offers share their
templates, so offer texts of one split are « included » (at least half of their 5-word fragments) in rows of
another split, and protocole.audit_contenu refuses that. Here:
  - every strict separation stays REQUIRED: unique pair_id; candidate_id, offer_id, mission_id and template_id
    disjoint between the three splits (brainhr_plus.splits.audit_splits, unchanged, no policy: the strictest
    reading); no near duplicate of cv_text at protocole.SEUIL_QUASI_DOUBLON (0.8), nor of offer_text at the same
    threshold (one text per offer_id); no identical user message or conversation and no near duplicate of the
    effective content (protocole.audit_contenu); no cv_text of one split included in a row of another split;
  - the inclusion of OFFER texts is MEASURED, reported per pair of splits, per direction, per role and as distinct
    offers, and DECLARED (status INCLUSIONS_OFFRES): it does not block, it is never hidden. The sealing writes the
    counts in audit.json and in scellement.json; the binding requires them, recomputes those of train|validation
    on the loaded rows and those of the test documents in train and validation from the fingerprints, and refuses
    any difference. There is no option, argument or variable that skips or zeroes this measure;
  - the role instructions (system messages) are measured per role and split: shared between splits (PARTAGE_DECLARE,
    as in Codex v3, where template_id passes the strict check only because it names the split, measured and declared)
    or proper to each split (DISTINCTES, as in the v4); the status is recomputed, never assumed;
  - on the Mac only, at sealing: the historical row validator (paires/valider_paires.valider_lignes: answer schema,
    canonical form, consistency, anchoring of every evidence) must refuse nothing; the content separation of offers
    and templates (paires/separation_contenus.controler) is measured and declared.
Rows are never changed; no key is made unique; no control is switched off.

If a later delivery passes protocole.sceller as is (no inclusion at all), the strict path applies unchanged; this
policy then seals the same rows with all inclusion counts at 0, and differs from the strict path only by the
correction below.

No answer of the test, even hashed, goes to the pod (defect 2.1 of the independent RJDB review): empreintes_test.json
holds no conversation fingerprint, only fingerprints of the inputs (identifiers, user messages, offers, 5-word
fragments of cv_text and offer_text). Declared, by construction of the data and not fixable here: the CV JSON given
to MH, NH and Rerank is the Extract reference of the same CV, so the Extract answers of the test are present, in
clear, inside other test inputs (see PROTOCOLE_QUATRE_ROLES.md); predictions are made one input at a time.

  python3 -I -B scellement_quatre_roles.py sceller --train T --validation V --test X --sortie SCELLE --entrees ENTREES
"""
from __future__ import annotations

import argparse
import datetime
import importlib.util
import json
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any, Mapping

sys.path.insert(0, str(Path(__file__).resolve().parent))
import protocole as P  # noqa: E402
import scellement_extract as SE  # noqa: E402  (entree_de, empreinte_entree: the same functions for every policy)
from brainhr_plus import splits as S  # noqa: E402  (protocole put the research root on sys.path)

POLITIQUE = "quatre_roles_v1"
FONCTIONS = ("extract", "mh", "nh", "rerank")
SPECIFICATION = Path(__file__).resolve().parents[1] / "paires" / "specification_fonctions.json"   # the one in force
CLES = P.GROUP_KEYS                       # candidate_id, offer_id, mission_id, template_id: all required, all checked
CHAMPS = ("cv_text", "offer_text")
PARTAGE_DECLARE = "partage_declare"
DISTINCTES = "distinctes_entre_jeux"
INCLUSIONS_OFFRES = "offres_mesurees_declarees_non_bloquantes"
SEUIL_OFFRES = P.SEUIL_QUASI_DOUBLON
CLES_EMPREINTE = ("pair_id",) + CLES
OUTILS = {**P.OUTILS, "lanceur/scellement_extract.py": Path(SE.__file__).resolve(),
          "lanceur/scellement_quatre_roles.py": Path(__file__).resolve(), "paires/specification_fonctions.json": SPECIFICATION}
PAIRES_DIR = Path(__file__).resolve().parents[1] / "paires"
OUTILS_MAC = ("paires/valider_paires.py", "paires/separation_contenus.py", "paires/commun.py", "paires/specification_fonctions.json")
FICHIER_ENTREES, MANIFESTE_ENTREES = SE.FICHIER_ENTREES, SE.MANIFESTE_ENTREES
empreinte_entree = SE.empreinte_entree
entree_de = SE.entree_de


def specification_sha256() -> str:
    """SHA-256 of the specification in force (the installed file); absent: refusal, never a default value."""
    if not SPECIFICATION.is_file():
        raise P.Refus(P.REFUS_ENVIRONNEMENT, "specification_en_vigueur_absente", str(SPECIFICATION))
    return P.sha256_fichier(SPECIFICATION)


def outils_sha256() -> dict:
    specification_sha256()
    return {nom: P.sha256_fichier(p) for nom, p in OUTILS.items()}


# --- Rows ---------------------------------------------------------------------------------------------------------

def verifier_ligne(ligne: Mapping[str, Any], jeu: str, specification: str | None = None) -> None:
    """The row rules; « specification »: the SHA-256 in force, read once by the caller (read here when None)."""
    pid = ligne.get("pair_id")
    specification = specification or specification_sha256()
    f = ligne.get("fonction")
    if f not in FONCTIONS:
        raise P.Refus(P.REFUS_DONNEES, "fonction_hors_des_quatre_roles", {"pair_id": pid, "fonction": f})
    if ligne.get("specification_sha256") != specification:
        raise P.Refus(P.REFUS_DONNEES, "specification_differente_de_celle_en_vigueur",
                      {"pair_id": pid, "ligne": ligne.get("specification_sha256"), "en_vigueur": specification})
    if ligne.get("fictif") is not True:
        raise P.Refus(P.REFUS_DONNEES, "ligne_non_declaree_fictive", pid)
    for cle in CLES + ("cv_id",):
        v = ligne.get(cle)
        if not isinstance(v, str) or not v.strip():
            raise P.Refus(P.REFUS_DONNEES, f"{cle}_absent", pid)
    if (f == "extract") != (ligne.get("offer_text") is None):
        raise P.Refus(P.REFUS_DONNEES, "offre_incoherente_avec_le_role", {"pair_id": pid, "fonction": f})
    if "jeu_propose" in ligne and ligne["jeu_propose"] != jeu:
        raise P.Refus(P.REFUS_DONNEES, "jeu_propose_different_du_fichier", {"pair_id": pid, "jeu_propose": ligne["jeu_propose"], "fichier": jeu})
    msgs = P.valider_messages(ligne)
    if msgs[0]["role"] != "system":
        raise P.Refus(P.REFUS_DONNEES, "consigne_systeme_absente", pid)
    P.verifier_contrat(ligne)


def controler_structure(splits: Mapping[str, list]) -> dict:
    specification = specification_sha256()
    for nom, lignes in splits.items():
        for ligne in lignes:
            verifier_ligne(ligne, nom, specification)
    return P.controler_structure(splits)


def composition(splits: Mapping[str, list]) -> dict:
    out = {}
    for nom, lignes in splits.items():
        par = defaultdict(list)
        for l in lignes:
            par[l["fonction"]].append(l)
        out[nom] = {f: {"lignes": len(par[f]), "manifest_sha256": P.manifest_hash(par[f])} for f in FONCTIONS}
    return out


# --- Audit ----------------------------------------------------------------------------------------------------------

def _offres(lignes: list) -> list[dict]:
    """One text per offer_id (the strict audit compares rows; offers are compared once each)."""
    vues: dict[str, dict] = {}
    for l in lignes:
        if l.get("offer_text") is not None:
            vues.setdefault(l["offer_id"], {"pair_id": l["offer_id"], "offer_text": l["offer_text"]})
    return list(vues.values())


def _sens(docs: list, textes: list, ligne_de: Mapping[str, Mapping[str, Any]]) -> dict:
    """Inclusions of one split's documents in another split's texts, by field, by role of the document's row, as
    distinct documents and distinct offers; the largest share."""
    incl = P.inclusions(docs, textes)
    par_champ = Counter(x["document"][1] for x in incl)
    par_role = Counter(f"{ligne_de[x['document'][0]]['fonction']}:{x['document'][1]}" for x in incl)
    offres = {ligne_de[x["document"][0]]["offer_id"] for x in incl if x["document"][1] == "offer_text"}
    return {"total": len(incl), "par_champ": {c: par_champ.get(c, 0) for c in CHAMPS}, "par_role_et_champ": dict(sorted(par_role.items())),
            "documents_distincts": len({x["document"] for x in incl}), "offres_distinctes": len(offres),
            "part_max": max((x["part"] for x in incl), default=0.0), "exemples": incl[:5]}


def inclusions_mesurees(splits: Mapping[str, list]) -> dict:
    """Both directions of every pair of splits, as protocole.audit_contenu counts them, broken down."""
    docs = {n: P._docs(ls) for n, ls in splits.items()}
    textes = {n: P._textes(ls) for n, ls in splits.items()}
    ligne_de = {l["pair_id"]: l for ls in splits.values() for l in ls}
    out = {}
    for na, nb in combinations(splits, 2):
        b_dans_a, a_dans_b = _sens(docs[nb], textes[na], ligne_de), _sens(docs[na], textes[nb], ligne_de)
        out[f"{na}|{nb}"] = {f"{nb}_dans_{na}": b_dans_a, f"{na}_dans_{nb}": a_dans_b, "total": b_dans_a["total"] + a_dans_b["total"],
                             "par_champ": {c: b_dans_a["par_champ"][c] + a_dans_b["par_champ"][c] for c in CHAMPS}}
    return out


def statut_consignes(sha256_par_jeu: Mapping[str, list]) -> str:
    """PARTAGE_DECLARE when one instruction of a role appears in two splits, DISTINCTES otherwise: measured, not assumed."""
    jeux = [set(x) for x in sha256_par_jeu.values()]
    return PARTAGE_DECLARE if any(a & b for i, a in enumerate(jeux) for b in jeux[i + 1:]) else DISTINCTES


def consignes(splits: Mapping[str, list]) -> dict:
    """The role instructions: distinct system messages per role and split, and whether splits share them."""
    par = {f: {n: sorted({P.sha256_octets(l["messages"][0]["content"].encode()) for l in ls if l["fonction"] == f})
               for n, ls in splits.items()} for f in FONCTIONS}
    out = {}
    for f, v in par.items():
        ensembles = [set(x) for x in v.values() if x]
        out[f] = {"sha256_par_jeu": v, "distinctes_par_jeu": {n: len(x) for n, x in v.items()},
                  "identiques_dans_les_jeux": bool(ensembles) and all(e == ensembles[0] for e in ensembles), "status": statut_consignes(v)}
    return out


def cles_declarees(splits: Mapping[str, list]) -> dict:
    """What the identifiers are, measured: never used to pass or fail, written so that nobody reads more into them."""
    out = {}
    for n, ls in splits.items():
        ex = [l for l in ls if l["fonction"] == "extract"]
        ma = [l for l in ls if l["fonction"] != "extract"]
        out[n] = {"lignes": len(ls),
                  "template_id_portant_le_nom_du_jeu": sum(f":{n}:" in l["template_id"] for l in ls),
                  "candidate_id_egal_cv_id": sum(l["candidate_id"] == l["cv_id"] for l in ls),
                  "extract_offre_fictive_sans_offre": sum(l["offer_id"] == f"sans_offre:{l['cv_id']}" for l in ex),
                  "extract_mission_fictive_sans_mission": sum(l["mission_id"] == f"sans_mission:{l['cv_id']}" for l in ex),
                  "extract": len(ex), "roles_avec_offre": len(ma),
                  "mission_egale_offre": sum(l["mission_id"] == l["offer_id"] for l in ma),
                  "cv_distincts": len({l["cv_id"] for l in ls}), "offres_distinctes": len({l["offer_id"] for l in ma}),
                  "cv_par_offre": dict(sorted(Counter(Counter(l["offer_id"] for l in ma if l["fonction"] == "mh").values()).items()))}
    return out


def audit(splits: Mapping[str, list]) -> dict:
    """The strict identifier audit (unchanged), the offer near duplicates, the content audit, the measured inclusions.
    « propre »: every required separation verified, no identical or near-duplicate content, no CV included; the offer
    inclusions are measured and declared, outside of « propre »."""
    rapport = S.audit_splits(splits)                        # no policy: every key REQUIRED; cv_text at 0.8
    rapport.update({"politique": POLITIQUE, "contrat_version": P.CONTRAT_VERSION, "composition": composition(splits),
                    "seuils": {"cv_text": P.SEUIL_QUASI_DOUBLON, "offer_text": SEUIL_OFFRES, "inclusion": P.SEUIL_INCLUSION},
                    "offres_quasi_identiques": {}})
    for na, nb in combinations(splits, 2):
        paire = f"{na}|{nb}"
        offres = S.find_near_duplicates(_offres(splits[na]), _offres(splits[nb]), SEUIL_OFFRES, text_key="offer_text")
        rapport["offres_quasi_identiques"][paire] = offres
        rapport["checks"][paire]["offer_text"] = {"status": S.OVERLAP_OBSERVED if offres else S.DISJOINT_VERIFIED,
                                                  "requirement": S.REQUIRED, "shared_count": len(offres), "violates_claim": bool(offres)}
        if offres:
            rapport["violations"].append({"pair": paire, "key": "offer_text", "status": S.OVERLAP_OBSERVED})
    rapport["clean"] = not rapport["violations"]
    cm = P.audit_contenu(splits)
    rapport["contenu_modele"] = cm
    incl = inclusions_mesurees(splits)
    rapport["inclusions"] = {"status": INCLUSIONS_OFFRES, "seuil": P.SEUIL_INCLUSION, "paires": incl,
                             "texte": ("documents (cv_text, offer_text) d'un jeu dont au moins la moitié des fragments de 5 mots "
                                       "figurent dans une ligne d'un autre jeu : CV exigés à 0 ; offres mesurées, déclarées, non bloquantes")}
    rapport["consignes"] = consignes(splits)
    rapport["cles_declarees"] = cles_declarees(splits)
    rapport["contenu_exige"] = {p: {k: v[k] for k in ("utilisateurs_identiques", "conversations_identiques", "quasi_doublons")}
                                for p, v in cm["paires"].items()}
    coherent = all(cm["paires"][p]["inclusions"] == incl[p]["total"] for p in incl)
    cv_inclus = {p: v["par_champ"]["cv_text"] for p, v in incl.items()}
    rapport["inclusions_coherentes_avec_l_audit_de_contenu"] = coherent
    rapport["propre"] = (rapport["clean"] and coherent and not any(cv_inclus.values())
                         and all(v == 0 for c in rapport["contenu_exige"].values() for v in c.values()))
    return rapport


def declaration_inclusions(au: Mapping[str, Any]) -> dict:
    """The counts the sealing writes in scellement.json, from the audit."""
    return {"status": INCLUSIONS_OFFRES, "seuil": P.SEUIL_INCLUSION,
            "paires": {p: {"total": v["total"], "par_champ": v["par_champ"],
                           **{s: {"total": v[s]["total"], "par_champ": v[s]["par_champ"], "offres_distinctes": v[s]["offres_distinctes"]}
                              for s in v if "_dans_" in s}} for p, v in au["inclusions"]["paires"].items()}}


# --- Mac-only measures, at sealing ---------------------------------------------------------------------------------

def _module_paires(nom: str):
    cle = f"paires_{nom}"
    if cle not in sys.modules:
        spec = importlib.util.spec_from_file_location(cle, PAIRES_DIR / f"{nom}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[cle] = module
        spec.loader.exec_module(module)
    return sys.modules[cle]


def mesures_mac(splits: Mapping[str, list]) -> dict:
    """The historical row validator (must refuse nothing) and the content separation of offers and templates
    (measured, declared). Needs paires/, which never goes to the pod; bound to the sealing through audit.json."""
    V = _module_paires("valider_paires")
    SC = _module_paires("separation_contenus")
    spec, spec_sha = V.K.charger_specification()
    contrat = {}
    for n, ls in splits.items():
        refus, avert = V.valider_lignes(ls, spec, spec_sha)
        contrat[n] = {"lignes": len(ls), "refus": len(refus), "avertissements": len(avert), "exemples_refus": sorted(refus)[:5]}
    refus_sc, mesures = SC.controler(splits)
    return {"outils_sha256": {nom: P.sha256_fichier(PAIRES_DIR.parent / nom) for nom in OUTILS_MAC},
            "specification_sha256": spec_sha,
            "contrat_par_cv": contrat,
            # sorted: separation_contenus walks sets, whose order changes from one process to another
            "separation_contenus": {"mesures": mesures, "constats": len(refus_sc), "exemples": sorted(refus_sc)[:5],
                                    "status": "mesure_declaree : gabarits d'une même famille entre jeux (consigne partagée par rôle) et "
                                              "offres incluses (gabarits d'offres) ; offres identiques ou quasi identiques exigées à 0"}}


# --- Fingerprints, sealing -------------------------------------------------------------------------------------------

def empreintes(lignes: list) -> dict:
    """Inputs only: never a fingerprint that covers an answer (review of RJDB, defect 2.1)."""
    return {"politique": POLITIQUE, "manifest_sha256": P.manifest_hash(lignes), "taille": len(lignes),
            "par_fonction": {f: sum(l["fonction"] == f for l in lignes) for f in FONCTIONS},
            "couverture": {k: sum(l.get(k) not in (None, "") for l in lignes) for k in CLES_EMPREINTE},
            "distincts": {k: len({l[k] for l in lignes if l.get(k) not in (None, "")}) for k in CLES_EMPREINTE},
            "cles": {k: sorted({P.empreinte_cle(k, l[k]) for l in lignes if l.get(k) not in (None, "")}) for k in CLES_EMPREINTE},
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
    rapport["mesures_mac"] = mesures_mac(splits)
    rapport["specification_sha256"] = specification_sha256()
    rapport["manifest_sha256"] = {nom: P.manifest_hash(l[0]) for nom, l in lus.items()}
    rapport["fichiers_sha256"] = {nom: l[1] for nom, l in lus.items()}
    contrat_ok = all(c["refus"] == 0 for c in rapport["mesures_mac"]["contrat_par_cv"].values())
    rapport["propre"] = rapport["propre"] and contrat_ok
    octets_audit = P._ecrire(sortie / "audit.json", rapport)
    if not rapport["propre"]:
        raise P.Refus(P.REFUS_DONNEES, "audit_quatre_roles_non_propre ; rien n'est scellé",
                      {"separations": rapport["violations"], "contenu": rapport["contenu_exige"],
                       "cv_inclus": {p: v["par_champ"]["cv_text"] for p, v in rapport["inclusions"]["paires"].items()},
                       "contrat_par_cv": {n: c["refus"] for n, c in rapport["mesures_mac"]["contrat_par_cv"].items()}})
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
        "inclusions_declarees": declaration_inclusions(rapport),
        "consignes": {f: c["status"] for f, c in rapport["consignes"].items()},
        "specification_sha256": specification_sha256(),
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


# --- Binding ---------------------------------------------------------------------------------------------------------

def _champs(objet: Any) -> bool:
    return isinstance(objet, dict) and set(objet) == set(CHAMPS) and all(isinstance(v, int) and not isinstance(v, bool) and v >= 0
                                                                          for v in objet.values())


def lier(train: Path, validation: Path, audit_json: Path, empreintes_test: Path, scellement: Path,
         tailles_attendues: Mapping[str, int] | None = None) -> tuple[list, list, dict]:
    """protocole.lier for a four-role sealing; raise Refus otherwise. The caller trains on the returned lists."""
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
           "politique_quatre_roles_inscrite", {"scellement": sc.get("politique"), "audit": au.get("politique")})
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
           and {f: au["composition"]["test"][f]["lignes"] for f in FONCTIONS} == emp.get("par_fonction"),
           "composition_par_role_identique", {"recalculee": comp, "audit": au.get("composition")})
    # Every strict separation, as the strict path requires it, plus the offers at 0.8.
    exiger(au.get("policy") == P.POLITIQUE_STRICTE and au.get("clean") is True and not au.get("violations"), "audit_strict_et_propre")
    exiger(set(au["checks"]) == set(P.PAIRES) and set(au.get("offres_quasi_identiques", {})) == set(P.PAIRES), "audit_des_trois_paires",
           sorted(au["checks"]))
    statuts = {f"{paire}:{cle}": c["status"] for paire, cs in au["checks"].items() for cle, c in cs.items()}
    exiger(set(cle for cs in au["checks"].values() for cle in cs) == set(CLES) | set(CHAMPS)
           and all(s == S.DISJOINT_VERIFIED for s in statuts.values()), "toutes_separations_strictes_verifiees",
           {k: s for k, s in statuts.items() if s != S.DISJOINT_VERIFIED})
    exiger(au.get("seuils") == {"cv_text": P.SEUIL_QUASI_DOUBLON, "offer_text": SEUIL_OFFRES, "inclusion": P.SEUIL_INCLUSION},
           "seuils_de_l_audit")
    exiger(not any(au["near_duplicates"].values()) and not any(au["offres_quasi_identiques"].values()),
           "aucun_quasi_doublon_de_cv_ni_d_offre_dans_l_audit")
    cm = au.get("contenu_modele") or {}
    exiger(cm.get("contrat_version") == P.CONTRAT_VERSION and cm.get("seuil") == P.SEUIL_QUASI_DOUBLON
           and cm.get("seuil_inclusion") == P.SEUIL_INCLUSION and set(cm.get("paires", {})) == set(P.PAIRES)
           and all(p["utilisateurs_identiques"] == p["conversations_identiques"] == p["quasi_doublons"] == 0 for p in cm["paires"].values()),
           "contenu_effectif_sans_doublon", {p: {k: v for k, v in x.items() if not k.startswith("exemples")} for p, x in cm.get("paires", {}).items()})
    # The measured inclusions: present, consistent, CVs at 0, declared in the sealing exactly as audited.
    incl = (au.get("inclusions") or {}).get("paires") or {}
    exiger(au["inclusions"].get("status") == INCLUSIONS_OFFRES and au["inclusions"].get("seuil") == P.SEUIL_INCLUSION
           and set(incl) == set(P.PAIRES) and all(_champs(v.get("par_champ")) and v.get("total") == sum(v["par_champ"].values())
                                                  == cm["paires"][p]["inclusions"] for p, v in incl.items()),
           "inclusions_mesurees_presentes_et_coherentes", {p: (v.get("total"), cm["paires"][p].get("inclusions")) for p, v in incl.items()})
    exiger(all(v["par_champ"]["cv_text"] == 0 for v in incl.values()), "aucun_cv_inclus_d_un_jeu_a_l_autre",
           {p: v["par_champ"]["cv_text"] for p, v in incl.items()})
    exiger(sc.get("inclusions_declarees") == declaration_inclusions(au), "inclusions_declarees_au_scellement_comme_auditees")
    exiger(au.get("inclusions_coherentes_avec_l_audit_de_contenu") is True and au.get("propre") is True, "audit_quatre_roles_propre")
    cons = au.get("consignes") or {}
    cons_tv = consignes({"train": tr, "validation": va})
    exiger(set(cons) == set(FONCTIONS)
           and all(c.get("status") == statut_consignes(c.get("sha256_par_jeu") or {}) for c in cons.values())
           and all({n: cons[f]["sha256_par_jeu"].get(n) for n in ("train", "validation")} == cons_tv[f]["sha256_par_jeu"] for f in FONCTIONS)
           and sc.get("consignes") == {f: c.get("status") for f, c in cons.items()},
           "consignes_mesurees_et_declarees_par_role", {f: c.get("status") for f, c in cons.items()})
    exiger(sc.get("specification_sha256") == specification_sha256() == au.get("specification_sha256"),
           "specification_en_vigueur_identique_au_scellement", {"scellee": sc.get("specification_sha256"), "en_vigueur": specification_sha256()})
    mm = au.get("mesures_mac") or {}
    exiger(set((mm.get("contrat_par_cv") or {})) == {"train", "validation", "test"}
           and all(c.get("refus") == 0 for c in mm["contrat_par_cv"].values()) and mm.get("specification_sha256") == specification_sha256(),
           "contrat_par_cv_sans_refus_au_scellement", {n: c.get("refus") for n, c in (mm.get("contrat_par_cv") or {}).items()})
    # The loaded rows, re-audited here.
    exiger(controler_structure({"train": tr, "validation": va}) == {"train": len(tr), "validation": len(va)},
           "contrat_quatre_roles_des_lignes_chargees")
    recalcule = audit({"train": tr, "validation": va})
    exiger(recalcule["propre"], "audit_train_validation_recalcule",
           {"separations": recalcule["violations"], "contenu": recalcule["contenu_exige"]})
    tv = recalcule["inclusions"]["paires"]["train|validation"]
    exiger({"total": tv["total"], "par_champ": tv["par_champ"]} == {"total": incl["train|validation"]["total"],
                                                                    "par_champ": incl["train|validation"]["par_champ"]},
           "inclusions_train_validation_recalculees_identiques", {"recalcule": tv["total"], "scelle": incl["train|validation"]["total"]})
    n = emp["taille"]
    exiger(all(emp["couverture"].get(k) == n for k in CLES_EMPREINTE) and emp["distincts"]["pair_id"] == n
           and len(emp["cles"]["pair_id"]) == n and len(emp["contenus"]["utilisateur"]) >= 1,
           "empreintes_test_couvrent_chaque_ligne", {"taille": n, "couverture": emp.get("couverture")})
    exiger(set(emp.get("contenus", {})) == {"utilisateur"}, "empreintes_test_sans_aucune_reponse", sorted(emp.get("contenus", {})))
    charges = empreintes(tr + va)
    communs = {k: len(set(charges["cles"][k]) & set(emp["cles"][k])) for k in CLES_EMPREINTE}
    communs["contenu_utilisateur"] = len(set(charges["contenus"]["utilisateur"]) & set(emp["contenus"]["utilisateur"]))
    communs["offres_identiques"] = len(set(charges["offres"]) & set(emp.get("offres") or []))
    exiger(not any(communs.values()), "aucune_cle_ni_contenu_commun_avec_le_test", communs)
    docs_test = emp.get("documents", [])
    exiger(sum(d["champ"] == "cv_text" for d in docs_test) == n and all(d["fragments"] for d in docs_test),
           "empreintes_test_couvrent_chaque_document", len(docs_test))
    incl_test = P.inclusions([((i, d["champ"]), set(d["fragments"])) for i, d in enumerate(docs_test)], P._textes(tr + va))
    par_champ = Counter(x["document"][1] for x in incl_test)
    exiger(par_champ.get("cv_text", 0) == 0, "aucun_cv_du_test_inclus", [x for x in incl_test if x["document"][1] == "cv_text"][:10])
    attendu = sum(incl[p][s]["par_champ"]["offer_text"] for p, s in (("train|test", "test_dans_train"), ("validation|test", "test_dans_validation")))
    exiger(par_champ.get("offer_text", 0) == attendu, "inclusions_des_offres_du_test_recalculees_identiques",
           {"recalcule": par_champ.get("offer_text", 0), "scelle": attendu})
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
               "inclusions_declarees": sc["inclusions_declarees"], "consignes": sc["consignes"],
               "specification_sha256": sc["specification_sha256"]}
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
    print(json.dumps({"politique": sc["politique"], "tailles": sc["tailles"],
                      "composition": {j: {f: c["lignes"] for f, c in v.items()} for j, v in sc["composition"].items()},
                      "inclusions_declarees": {p: v["par_champ"] for p, v in sc["inclusions_declarees"]["paires"].items()},
                      "entrees_sha256": sc["entrees_test"]["sha256"]}, ensure_ascii=False))
    return P.OK


if __name__ == "__main__":
    raise SystemExit(main())
