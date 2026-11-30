#!/usr/bin/env python3
"""Validate training rows, assign them to the splits of a CV split already proposed, then seal.

  python3 -I -B valider_paires.py --paires paires.jsonl --decoupage decoupage_cv.jsonl --sortie NEW_DIR

Checks, in this order; every refusal is listed, and nothing is sealed if one remains:
  1. each row: row contract of ../lanceur/protocole.py (its own verifier_contrat), identifiers
     present, specification of the row equal to the current one, provenance present and valid,
     system message present, answer in strict JSON, written in the canonical form, following the
     schema of its function, and consistent with its input (specification_fonctions.json,
     "coherence"; the evidence check of section 4.3 for MH, NH, Rerank and Verify); with a specification of
     version 1.2 or later (decision D4, 9 Nov. 2026; v1.1 and this validator archived under historique/), also
     reponse_id present and unique, pair_id = « fonction:reponse_id », offer at the offre_json schema and CV JSON
     at the Extract answer schema for MH, NH and Rerank (test_valider_paires_v1_2.py);
  2. the CV split proposed (format of preparation_ft/preparer_ft.py: doc_id, grappe, jeu_propose,
     statut): every row's CV is in it with status "propose", the row's candidate_id is the CV's
     group, and a group never spans two splits. The split of a row is the split of its CV. Nothing
     is regrouped here, by inclusion family or otherwise: other fields are ignored;
  3. offers, missions, templates and candidate groups each appear in one split only (data protocol,
     PROTOCOLE_DONNEES_EVALUATION.md, lines 54 to 56), and the three splits are non-empty; then the
     content of offers and templates is compared across splits (separation_contenus.py): same text,
     near duplicate, inclusion, or same template family under another name are refused;
  4. sealing with protocole.sceller: row contract, strict identifier audit, near duplicates and
     inclusions of the CV and offer texts. Its refusal is reported with the audit it wrote.

Output, in NEW_DIR (must not exist): donnees/{train,validation,test}.jsonl, scellement/ (the
custodian's three pieces when sealing succeeds), rapport_validation.json.
Modes: "fictif" (command line) and "synthetique" (adaptateur_cms/ only, one declared source and
revision; every provenance must be the rule-supervised declaration of that source). Real data stay
closed. Exit codes: 0 sealed, 3 refused, 5 specification refused.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

ICI = Path(__file__).resolve().parent


def _commun():
    nom = "paires_commun"
    if nom not in sys.modules:
        spec = importlib.util.spec_from_file_location(nom, ICI / "commun.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[nom] = module
        spec.loader.exec_module(module)
    return sys.modules[nom]


K = _commun()
P = K.P


def _voisin(nom: str):
    cle = f"paires_{nom}"
    if cle not in sys.modules:
        spec = importlib.util.spec_from_file_location(cle, ICI / f"{nom}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[cle] = module
        spec.loader.exec_module(module)
    return sys.modules[cle]


S = _voisin("separation_contenus")
IDENTIFIANTS = ("candidate_id", "cv_id", "offer_id", "mission_id", "template_id")
SEPARES = ("candidate_id", "offer_id", "mission_id", "template_id")


# --- 1. Rows ------------------------------------------------------------------------------------

def _json(texte: str, ou: str, refus: list[str]) -> Any:
    try:
        return K.lire_json_strict(texte)
    except ValueError as e:
        refus.append(f"{ou} : JSON illisible ({e})")
        return None


def coherence(f: str, reponse: Mapping[str, Any], ligne: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    """Consistency of an answer with its input. Returns (refusals, warnings)."""
    refus, avert = [], []
    pid = ligne["pair_id"]
    if f == "extract":
        texte = K.nfkc(ligne["cv_text"])
        for e in reponse.get("experiences", []):
            for m in [e.get("title")] + list(e.get("missions", [])):
                if isinstance(m, str) and K.nfkc(m) not in texte:
                    avert.append(f"{pid} : « {m[:60]} » non retrouvé mot pour mot dans le CV")
        return refus, avert
    if f == "verify":
        entree = _json(ligne["cv_text"], f"{pid} : bloc CV_DATA", refus)
        if not isinstance(entree, dict) or set(entree) != {"cv_json", "texte_source", "evidence_map"}:
            return refus + [f"{pid} : le bloc CV_DATA de Verify doit être {{cv_json, texte_source, evidence_map}}"], avert
        verifs = reponse.get("verifications", [])
        if len(verifs) != len(entree["evidence_map"]):
            return refus + [f"{pid} : {len(verifs)} résultats pour {len(entree['evidence_map'])} entrées à vérifier"], avert
        for i, (e, v) in enumerate(zip(entree["evidence_map"], verifs)):
            attendu = K.verification_43(e, entree["cv_json"], entree["texte_source"])
            if v != attendu:
                refus.append(f"{pid} : résultat {i} {v} différent du contrôle déterministe {attendu}")
        return refus, avert
    cv = _json(ligne["cv_text"], f"{pid} : bloc CV_DATA", refus)
    offre = _json(ligne.get("offer_text") or "null", f"{pid} : bloc JOB_OFFER", refus)
    if refus or not isinstance(cv, dict) or not isinstance(offre, dict):
        return refus or [f"{pid} : CV ou offre absent"], avert

    def ancrer(entrees: Sequence[Mapping[str, Any]], ou: str) -> None:
        for j, e in enumerate(entrees):
            v = K.ancrage_au_chemin(e, cv)
            if not v["ok"]:
                refus.append(f"{pid} : {ou}[{j}] non ancré ({v['reason']})")

    if f == "mh":
        criteres = [m["criterion"] for m in offre.get("must_have", [])]
        donnes = [m.get("criterion") for m in reponse.get("must_have", [])]
        if donnes != criteres:
            refus.append(f"{pid} : critères {donnes} au lieu de ceux de l'offre {criteres}")
        tous = all(m.get("satisfied") for m in reponse.get("must_have", []))
        if reponse.get("phi") != int(tous):
            refus.append(f"{pid} : phi {reponse.get('phi')} incohérent avec les verdicts (attendu {int(tous)})")
        for i, m in enumerate(reponse.get("must_have", [])):
            if m.get("satisfied") and not m.get("evidence"):
                refus.append(f"{pid} : critère satisfait sans preuve ({m.get('criterion')})")
            ancrer(m.get("evidence", []), f"must_have[{i}].evidence")
    elif f == "nh":
        criteres = [m["criterion"] for m in offre.get("nice_to_have", [])]
        donnes = [m.get("criterion") for m in reponse.get("nice_to_have", [])]
        if donnes != criteres:
            refus.append(f"{pid} : critères {donnes} au lieu de ceux de l'offre {criteres}")
        manquants = sum(1 for m in reponse.get("nice_to_have", []) if m.get("missing"))
        if reponse.get("n_gaps") != manquants:
            refus.append(f"{pid} : n_gaps {reponse.get('n_gaps')} pour {manquants} critères manquants")
        for i, m in enumerate(reponse.get("nice_to_have", [])):
            if not m.get("missing") and not m.get("evidence"):
                refus.append(f"{pid} : critère présent sans preuve ({m.get('criterion')})")
            ancrer(m.get("evidence", []), f"nice_to_have[{i}].evidence")
    elif f == "rerank":
        ancrer(reponse.get("evidence_map", []), "evidence_map")
    return refus, avert


def _contexte(contexte: Mapping[str, Any] | None) -> dict:
    c = dict(contexte or {"mode": "fictif"})
    if c.get("mode") == "fictif":
        return {"mode": "fictif", "source": None, "revision": None, "fictif": True}
    if c.get("mode") == "synthetique" and c.get("source") in K.SOURCES_SYNTHETIQUES and isinstance(c.get("revision"), str):
        return {**c, "fictif": K.SOURCES_SYNTHETIQUES[c["source"]]["fictif"]}
    raise K.RefusPaires(K.REFUS_DONNEES, "mode_non_ouvert", c)


def version_au_moins(spec: Mapping[str, Any], attendue: tuple[int, ...]) -> bool:
    try:
        return tuple(int(x) for x in str(spec.get("version", "0")).split(".")) >= attendue
    except ValueError:
        return False


def controles_v1_2(f: str, ligne: Mapping[str, Any], spec: Mapping[str, Any]) -> list[str]:
    """Specification 1.2 (decision D4): reponse_id on every row and pair_id = « fonction:reponse_id »; for MH, NH and
    Rerank, the offer follows entrees.offre.offre_json and the CV JSON follows the Extract answer schema."""
    pid = ligne.get("pair_id")
    refus = []
    rid = ligne.get("reponse_id")
    if not isinstance(rid, str) or not rid.strip():
        refus.append(f"{pid} : reponse_id absent (spécification 1.2)")
    elif pid != f"{f}:{rid}":
        refus.append(f"{pid} : pair_id différent de « {f}:{rid} » (spécification 1.2)")
    if f in ("mh", "nh", "rerank"):
        tampon: list[str] = []
        offre = _json(ligne.get("offer_text") or "null", f"{pid} : bloc JOB_OFFER", tampon)
        cv = _json(ligne.get("cv_text") or "null", f"{pid} : bloc CV_DATA", tampon)
        schema_offre = spec["entrees"]["offre"]["schema"]["properties"]["offre_json"]
        schema_cv = spec["fonctions"]["extract"]["reponse"]["schema"]
        refus += tampon
        if isinstance(offre, dict):
            refus += [f"{pid} : offre hors schéma offre_json : {e}" for e in K.erreurs_schema(offre, schema_offre, "offre")]
        if isinstance(cv, dict):
            refus += [f"{pid} : CV JSON hors schéma Extract : {e}" for e in K.erreurs_schema(cv, schema_cv, "cv")]
    return refus


def valider_lignes(lignes: Sequence[Mapping[str, Any]], spec: Mapping[str, Any], spec_sha: str,
                   contexte: Mapping[str, Any] | None = None) -> tuple[list[str], list[str]]:
    ctx = _contexte(contexte)
    refus, avert = [], []
    vus = Counter(l.get("pair_id") for l in lignes)
    refus += [f"pair_id en double {p}" for p, n in vus.items() if n > 1]
    v12 = version_au_moins(spec, (1, 2))
    if v12:
        rids = Counter(l.get("reponse_id") for l in lignes if isinstance(l.get("reponse_id"), str))
        refus += [f"reponse_id en double {r}" for r, n in rids.items() if n > 1]
    for i, l in enumerate(lignes):
        pid = l.get("pair_id") or f"ligne {i + 1}"
        f = l.get("fonction")
        if f not in K.FONCTIONS:
            refus.append(f"{pid} : fonction inconnue {f!r}")
            continue
        if l.get("specification_sha256") != spec_sha:
            refus.append(f"{pid} : construite avec une autre spécification ({l.get('specification_sha256')})")
        if l.get("fictif") is not ctx["fictif"] or (ctx["fictif"] and not K.marque_fictive(l.get("cv_text"))):
            refus.append(f"{pid} : mode réel non ouvert dans cette version ; ligne non marquée par la phrase fictive")
        try:
            P.verifier_contrat(l)
        except P.Refus as e:
            refus.append(f"{pid} : contrat de ligne : {e.motif}")
            continue
        for k in IDENTIFIANTS:
            if not isinstance(l.get(k), str) or not l[k].strip():
                refus.append(f"{pid} : identifiant {k} absent")
        if K.AVEC_OFFRE[f] != (l.get("offer_text") is not None):
            refus.append(f"{pid} : présence de l'offre incohérente avec la fonction {f}")
            continue
        refus += [f"{pid} : provenance : {e}" for e in K.erreurs_provenance(l.get("provenance"), ctx["mode"], ctx["source"], ctx["revision"])]
        msgs = l["messages"]
        if msgs[0]["role"] != "system":
            refus.append(f"{pid} : consigne système absente")
        schema = spec["fonctions"][f]["reponse"]["schema"]
        reponse = _json(msgs[-1]["content"], f"{pid} : réponse", refus)
        if reponse is None:
            continue
        err = K.erreurs_schema(reponse, schema, "reponse")
        if err:
            refus += [f"{pid} : {e}" for e in err]
            continue
        if K.serialiser(reponse, schema) != msgs[-1]["content"]:
            refus.append(f"{pid} : réponse hors de la forme canonique (ordre des champs ou mise en forme)")
        r, a = coherence(f, reponse, l)
        refus += r
        avert += a
        if v12:
            refus += controles_v1_2(f, l, spec)
    return refus, avert


# --- 2 and 3. Split already proposed, then separation -------------------------------------------

def appliquer_decoupage(lignes: Sequence[Mapping[str, Any]], decoupage: Sequence[Mapping[str, Any]]) -> tuple[dict[str, list], list[str]]:
    """The split of each row is the proposed split of its CV; nothing is regrouped."""
    refus: list[str] = []
    par_doc: dict[str, Mapping[str, Any]] = {}
    for i, d in enumerate(decoupage):
        doc, grappe, jeu = d.get("doc_id"), d.get("grappe"), d.get("jeu_propose")
        if not isinstance(doc, str) or not doc or not isinstance(grappe, str) or not grappe or jeu not in K.JEUX:
            refus.append(f"découpage ligne {i + 1} : doc_id, grappe ou jeu_propose invalide")
        elif doc in par_doc:
            refus.append(f"découpage : document en double {doc}")
        else:
            par_doc[doc] = d
    jeux_grappe: dict[str, set] = defaultdict(set)
    for d in par_doc.values():
        if d.get("statut") == "propose":
            jeux_grappe[d["grappe"]].add(d["jeu_propose"])
    refus += [f"découpage : la grappe {g} est proposée dans plusieurs jeux {sorted(j)}" for g, j in sorted(jeux_grappe.items()) if len(j) > 1]
    splits: dict[str, list] = {j: [] for j in K.JEUX}
    for l in lignes:
        d = par_doc.get(l.get("cv_id"))
        if d is None:
            refus.append(f"{l.get('pair_id')} : CV {l.get('cv_id')} absent du découpage proposé")
        elif d.get("statut") != "propose":
            refus.append(f"{l.get('pair_id')} : CV {l.get('cv_id')} de statut {d.get('statut')!r}, seul « propose » est admis")
        elif l.get("candidate_id") != d["grappe"]:
            refus.append(f"{l.get('pair_id')} : candidate_id {l.get('candidate_id')} différent de la grappe {d['grappe']}")
        else:
            splits[d["jeu_propose"]].append(l)
    for k in SEPARES:
        jeux: dict[str, set] = defaultdict(set)
        for j, ls in splits.items():
            for l in ls:
                jeux[l[k]].add(j)
        refus += [f"{k} {v} présent dans plusieurs jeux {sorted(s)}" for v, s in sorted(jeux.items()) if len(s) > 1]
    refus += [f"jeu {j} vide" for j, ls in splits.items() if not ls]
    return splits, refus


# --- 4. Sealing ----------------------------------------------------------------------------------

def sceller(splits: Mapping[str, list], sortie: Path) -> dict:
    donnees = sortie / "donnees"
    donnees.mkdir(parents=True, exist_ok=False)
    fichiers = {j: donnees / f"{j}.jsonl" for j in K.JEUX}
    sha = {j: P.ecrire_jsonl(fichiers[j], splits[j]) for j in K.JEUX}
    try:
        sc = P.sceller(fichiers["train"], fichiers["validation"], fichiers["test"], sortie / "scellement")
    except P.Refus as e:
        return {"scelle": False, "motif": e.motif, "details": e.details, "fichiers_sha256": sha}
    return {"scelle": True, "scellement_sha256": K.sha256_fichier(sortie / "scellement" / "scellement.json"),
            "audit_sha256": sc["audit_sha256"], "fichiers_sha256": sha, "tailles": sc["tailles"]}


def valider(lignes: Sequence[Mapping[str, Any]], decoupage: Sequence[Mapping[str, Any]], spec: Mapping[str, Any],
            spec_sha: str, sortie: Path, contexte: Mapping[str, Any] | None = None) -> dict:
    ctx = _contexte(contexte)
    sortie = Path(sortie)
    sortie.mkdir(parents=True, exist_ok=False)
    refus, avert = valider_lignes(lignes, spec, spec_sha, ctx)
    splits, refus_dec = appliquer_decoupage(lignes, decoupage)
    refus += refus_dec
    mesures_contenus = {}
    if not refus:
        refus_contenus, mesures_contenus = S.controler(splits)
        refus += refus_contenus
    rapport: dict[str, Any] = {"mode": ctx["mode"], "source": ctx["source"], "revision": ctx["revision"],
                               "lignes": len(lignes), "refus": refus, "avertissements": avert, "contenus": mesures_contenus,
                               "specification_sha256": spec_sha, "protocole_py_sha256": K.PROTOCOLE_SHA256,
                               "contrat_version": P.CONTRAT_VERSION, "validateur_sha256": K.sha256_fichier(Path(__file__))}
    if not refus:
        rapport["par_jeu"] = {j: {"lignes": len(ls), "par_fonction": dict(Counter(l["fonction"] for l in ls)),
                                  "par_provenance": dict(Counter(l["provenance"]["type"] for l in ls))} for j, ls in splits.items()}
        rapport["scellement"] = sceller(splits, sortie)
    rapport["valide"] = not refus and rapport.get("scellement", {}).get("scelle", False)
    with open(sortie / "rapport_validation.json", "x", encoding="utf-8") as fh:
        fh.write(json.dumps(rapport, ensure_ascii=False, indent=2, sort_keys=True, default=str) + "\n")
    return rapport


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--paires", required=True, type=Path)
    p.add_argument("--decoupage", required=True, type=Path)
    p.add_argument("--sortie", required=True, type=Path)
    a = p.parse_args(argv)
    try:
        if a.sortie.exists():
            raise K.RefusPaires(K.REFUS_DONNEES, "sortie_deja_presente", str(a.sortie))
        spec, spec_sha = K.charger_specification()
        lignes, sha_lignes = K.lire_jsonl_strict(a.paires)
        decoupage, sha_dec = K.lire_jsonl_strict(a.decoupage)
        rapport = valider(lignes, decoupage, spec, spec_sha, a.sortie)
    except K.RefusPaires as e:
        print(f"REFUS {e.code} {e.motif} {e.details or ''}", file=sys.stderr)
        return e.code
    resume = {"valide": rapport["valide"], "lignes": rapport["lignes"], "refus": len(rapport["refus"]),
              "avertissements": len(rapport["avertissements"]), "paires_sha256": sha_lignes, "decoupage_sha256": sha_dec}
    if "scellement" in rapport:
        resume["scellement"] = {k: v for k, v in rapport["scellement"].items() if k != "details"}
    print(json.dumps(resume, ensure_ascii=False, default=str))
    for x in rapport["refus"][:50]:
        print(f"  - {x}", file=sys.stderr)
    return 0 if rapport["valide"] else K.REFUS_DONNEES


if __name__ == "__main__":
    sys.exit(main())
