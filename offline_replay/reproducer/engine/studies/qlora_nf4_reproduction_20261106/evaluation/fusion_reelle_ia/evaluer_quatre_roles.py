#!/usr/bin/env python3
"""Core source-aware evaluation for the exploratory synthetic/real-AI fusion.

Production campaign entry point: evaluer_campagne.py, which also binds the declared local
full-test hash and input hash to CORPUS_FIGE.json. This module provides reusable metrics
and fixture-oriented CLI tests; it must not replace that campaign binding.

Synthetic sources retain specification1.2 and their historical conventions. Real references
use specification1.3, preserving unknown facts and partial dates. Real agreement is agreement
with a machine teacher, never human accuracy or a measured recruitment outcome. Results are
separated by source and role; no aggregate mixes their score semantics. The325 synthetic
development rows were already audited and75 Vision rows previously evaluated at pilotA.
No independent confirmatory test is reserved.

Strict JSON, schema and EOS are required; invalid/truncated generations stay in denominators.
Real known-fact F1 excludes null and empty unknown scalar fields. Source coverage and full
schema/exact agreement are reported separately. Bootstrap uses connected CV/candidate/offer
groups; no interval is estimated for one group. Test references remain local, predictions
are bound to their own input hashes, and no prediction file is repaired.

Exit0: written;3: data refusal;5: environment/freeze refusal. Standard library, no network/GPU.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

ICI = Path(__file__).resolve().parent
ETUDE = ICI.parents[1]
VERSION = "4-fusion-reelle-ia-exploratoire"

# --- Choix gelés (PLAN_EVALUATION_QUATRE_ROLES.md) -------------------------------------------------------------------
ROLES = ("extract", "mh", "nh", "rerank")
PREMIER_RANG = {
    "extract": "f1_feuilles",
    "mh": "exactitude_phi",
    "nh": "exactitude_n_gaps",
    "rerank": "erreur_absolue_moyenne_r",
}
PLUS_BAS_MEILLEUR = (
    "erreur_absolue_moyenne_r",
    "erreur_absolue_moyenne_n_gaps",
    "erreur_absolue_moyenne_score",
    "part_affirmations_sans_preuve",
)
GRAINE_BOOTSTRAP = 20261109
TIRAGES_BOOTSTRAP = 10000
NIVEAU_INTERVALLE = 0.95
TOLERANCE_R = 5e-4  # r arrondi au millième (REGLES_V4.md § 7.7) : un demi-millième
TOLERANCE_SCORE = 1e-9
FINS = ("eos", "longueur_max", "autre")
NATURES_MODELE = {"base": "base_nf4", "affine": "base_nf4_et_adaptateur"}
MODELES = ("base", "affine")
FICHIER_PREDICTIONS, FICHIER_MANIFESTE = "predictions.jsonl", "manifeste.json"
NOM_PLAN, NOM_GEL = "PLAN_EVALUATION_QUATRE_ROLES.md", "GEL_SHA256.txt"
NOM_RESULTATS, NOM_RESUME = "resultats_quatre_roles.json", "resume_quatre_roles.md"
OK, REFUS_DONNEES, REFUS_ENVIRONNEMENT = 0, 3, 5
AVERTISSEMENTS = (
    "Expérience exploratoire: 6000 exemples synthétiques plus CV réels désidentifiés annotés par IA; aucun gold humain.",
    "Références réelles = annotations machine ancrées (modèle de langage), pas vérité indépendante ni résultat de recrutement; brouillons Llama locaux refusés pour défaut de qualité.",
    "Offres réelles = instantanés structurés du produit, annonces originales non retrouvées; associations CV-offre construites et familles séparées.",
    "Extract réel1.3 conserve dates partielles et nulls; F1 sur faits connus exclut les nulls; conformité du schéma et couverture temporelle rapportées séparément.",
    "Rerank réel = appréciation faible d'enseignant, distincte de l'oracle déterministe V4.4. Aucun score global mélangeant les sources.",
    "Test de développement uniquement;325 synthétiques déjà audités dont75 Vision déjà évalués au piloteA; aucun test confirmatoire indépendant.",
    "D10 et Holm9 posthoc relativement à V4.3; échecs D8/D9 antérieurs conservés. Peu de familles d'offres réelles: petits dénominateurs/domain shift.",
)


class Refus(Exception):
    def __init__(self, code: int, motif: str, details: Any = None):
        super().__init__(
            f"{motif} {json.dumps(details, ensure_ascii=False, default=str)[:1500] if details is not None else ''}"
        )
        self.code, self.motif, self.details = code, motif, details


def _commun():
    nom = "paires_commun"
    if nom not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            nom, ETUDE / "paires" / "commun.py"
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[nom] = module
        spec.loader.exec_module(module)
    return sys.modules[nom]


K = _commun()
SPEC, SPEC_SHA256 = K.charger_specification()
SCHEMAS = {f: SPEC["fonctions"][f]["reponse"]["schema"] for f in ROLES}
REAL_SPEC_PATH = ETUDE / "runs/fusion_reelle_20261110/SPECIFICATION_REELLE_1_3.json"
REAL_SPEC, REAL_SPEC_SHA256 = K.charger_specification(REAL_SPEC_PATH)
REAL_SCHEMAS = {f: REAL_SPEC["fonctions"][f]["reponse"]["schema"] for f in ROLES}


def response_schema(row):
    return (
        REAL_SCHEMAS[row["fonction"]]
        if row.get("source_id") == "reel_ia"
        else SCHEMAS[row["fonction"]]
    )


FICHIERS_GELES = {
    "evaluer_quatre_roles.py": ICI / "evaluer_quatre_roles.py",
    NOM_PLAN: ICI / NOM_PLAN,
    "temoins_quatre_roles.py": ICI / "temoins_quatre_roles.py",
    "../../paires/commun.py": ETUDE / "paires" / "commun.py",
    "../../paires/specification_fonctions.json": ETUDE
    / "paires"
    / "specification_fonctions.json",
    "evaluer_campagne.py": ICI / "evaluer_campagne.py",
    "CORPUS_FIGE.json": ICI / "CORPUS_FIGE.json",
    "../../runs/fusion_reelle_20261110/SPECIFICATION_REELLE_1_3.json": REAL_SPEC_PATH,
}


def sha256_octets(octets: bytes) -> str:
    return hashlib.sha256(octets).hexdigest()


def sha256_fichier(chemin: Path) -> str:
    return sha256_octets(Path(chemin).read_bytes())


def empreinte_entree(messages: list) -> str:
    """Même définition que lanceur/scellement_extract.empreinte_entree (JSON canonique, séparateurs compacts)."""
    return sha256_octets(
        json.dumps(
            messages, ensure_ascii=False, sort_keys=True, separators=(",", ":")
        ).encode()
    )


def norm(texte: Any) -> str:
    return K.nfkc(texte).strip() if isinstance(texte, str) else texte


# --- Test ------------------------------------------------------------------------------------------------------------


def _bloc(user: str, ouvre: str, ferme: str) -> str | None:
    if ouvre not in user:
        return None
    return user.split(ouvre, 1)[1].split(ferme, 1)[0]


class Groupes:
    """Composantes connexes des CV, des candidats et des offres (union-find) : l'unité du bootstrap."""

    def __init__(self):
        self.parent: dict[str, str] = {}

    def trouver(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def unir(self, a: str, b: str) -> None:
        ra, rb = self.trouver(a), self.trouver(b)
        if ra != rb:
            self.parent[max(ra, rb)] = min(ra, rb)


def lire_test(chemin: Path, sha_declare: str) -> dict:
    octets = Path(chemin).read_bytes()
    sha = sha256_octets(octets)
    if sha != sha_declare:
        raise Refus(
            REFUS_DONNEES,
            "test_different_de_l_empreinte_declaree",
            {"lu": sha, "declare": sha_declare},
        )
    lignes = []
    for i, brut in enumerate(octets.decode("utf-8").splitlines(), start=1):
        if brut.strip():
            try:
                lignes.append(K.lire_json_strict(brut))
            except ValueError as exc:
                raise Refus(
                    REFUS_DONNEES,
                    "test_ligne_illisible",
                    {"ligne": i, "erreur": str(exc)},
                ) from None
    test, cas, groupes, entrees_cv = {}, defaultdict(dict), Groupes(), set()
    for l in lignes:
        pid, f = l.get("pair_id"), l.get("fonction")
        if f not in ROLES or not isinstance(pid, str) or pid in test:
            raise Refus(
                REFUS_DONNEES, "test_ligne_hors_format", {"pair_id": pid, "fonction": f}
            )
        msgs = l.get("messages")
        if not isinstance(msgs, list) or [m.get("role") for m in msgs] != [
            "system",
            "user",
            "assistant",
        ]:
            raise Refus(REFUS_DONNEES, "test_messages_hors_format", pid)
        try:
            reference = K.lire_json_strict(msgs[-1]["content"])
        except ValueError as exc:
            raise Refus(
                REFUS_DONNEES,
                "test_reference_illisible",
                {"pair_id": pid, "erreur": str(exc)},
            ) from None
        if (
            l.get("source_id") == "reel_ia"
            and l.get("specification_sha256") != REAL_SPEC_SHA256
        ):
            raise Refus(REFUS_DONNEES, "real_reference_specification_mismatch", pid)
        err = K.erreurs_schema(reference, response_schema(l))
        if err:
            raise Refus(
                REFUS_DONNEES,
                "test_reference_hors_schema",
                {"pair_id": pid, "erreurs": err[:5]},
            )
        cv_id, offre_id, cand = l.get("cv_id"), l.get("offer_id"), l.get("candidate_id")
        if not all(isinstance(x, str) and x for x in (cv_id, offre_id, cand)):
            raise Refus(REFUS_DONNEES, "test_identifiants_absents", pid)
        # Unit of the bootstrap: connected components of CVs, CANDIDATES and offers. Two CVs of one candidate (the
        # injection twins of the v4, REGLES_V4.md § 3.10) are one group, never two independent draws.
        groupes.unir(f"cv:{cv_id}", f"cand:{cand}")
        if f != "extract":
            groupes.unir(f"cv:{cv_id}", f"offre:{offre_id}")
            bloc_cv = _bloc(msgs[1]["content"], "<CV_DATA>", "</CV_DATA>")
            try:
                cv_json, offre = (
                    K.lire_json_strict(bloc_cv),
                    K.lire_json_strict(l.get("offer_text") or "null"),
                )
            except (ValueError, TypeError) as exc:
                raise Refus(
                    REFUS_DONNEES,
                    "test_blocs_illisibles",
                    {"pair_id": pid, "erreur": str(exc)},
                ) from None
            if not isinstance(cv_json, dict) or not isinstance(offre, dict):
                raise Refus(REFUS_DONNEES, "test_blocs_non_objets", pid)
            if cv_id in cas and K.json_canonique(
                cas[cv_id]["cv_json"]
            ) != K.json_canonique(cv_json):
                raise Refus(
                    REFUS_DONNEES,
                    "cv_json_different_entre_les_lignes_du_meme_cv",
                    cv_id,
                )
            cas[cv_id].update(
                {"cv_json": cv_json, "offre": offre, "offre_id": offre_id}
            )
            entrees_cv.add(K.json_canonique(cv_json))
        test[pid] = {
            "pair_id": pid,
            "fonction": f,
            "cv_id": cv_id,
            "offer_id": offre_id,
            "reference": reference,
            "messages": msgs,
            "source_id": l.get("source_id", "essai"),
            "response_schema": response_schema(l),
        }
    for t in test.values():
        t["groupe"] = groupes.trouver(f"cv:{t['cv_id']}")
    extract = [t for t in test.values() if t["fonction"] == "extract"]
    return {
        "lignes": test,
        "cas": dict(cas),
        "sha256": sha,
        "effectifs": dict(Counter(t["fonction"] for t in test.values())),
        "groupes": sorted({t["groupe"] for t in test.values()}),
        "references_extract_dans_les_entrees": {
            "lignes_extract": len(extract),
            "trouvees": sum(
                K.json_canonique(t["reference"]) in entrees_cv for t in extract
            ),
        },
    }


# --- Prédictions ---------------------------------------------------------------------------------------------------------


def empreinte_entrees_du_manifeste(manifeste: Mapping[str, Any]) -> str | None:
    t = manifeste.get("entrees")
    f = t.get("fichiers_sha256") if isinstance(t, Mapping) else None
    v = f.get("entrees") if isinstance(f, Mapping) else None
    return v if isinstance(v, str) else None


def _fini(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def charger_predictions(
    dossier: Path, test: Mapping[str, Any], nature: str, empreinte_entrees: str
) -> dict:
    dossier = Path(dossier)
    chemins = {
        "predictions": dossier / FICHIER_PREDICTIONS,
        "manifeste": dossier / FICHIER_MANIFESTE,
    }
    manquants = [str(p) for p in chemins.values() if not p.is_file()]
    if manquants:
        raise Refus(REFUS_DONNEES, "dossier_de_predictions_incomplet", manquants)
    octets = {k: p.read_bytes() for k, p in chemins.items()}
    try:
        manifeste = K.lire_json_strict(octets["manifeste"].decode("utf-8"))
    except (ValueError, UnicodeDecodeError) as exc:
        raise Refus(
            REFUS_DONNEES,
            "manifeste_illisible",
            {"dossier": str(dossier), "erreur": str(exc)},
        ) from None
    if not isinstance(manifeste, dict) or manifeste.get("statut") != "termine":
        raise Refus(
            REFUS_DONNEES,
            "run_de_prediction_non_termine",
            {"dossier": str(dossier), "statut": (manifeste or {}).get("statut")},
        )
    nature_lue = (
        (manifeste.get("modele") or {}).get("nature")
        if isinstance(manifeste.get("modele"), Mapping)
        else None
    )
    if nature_lue != nature:
        raise Refus(
            REFUS_DONNEES,
            "nature_du_modele_inattendue",
            {"dossier": str(dossier), "lue": nature_lue, "attendue": nature},
        )
    emp = empreinte_entrees_du_manifeste(manifeste)
    if emp != empreinte_entrees:
        raise Refus(
            REFUS_DONNEES,
            "predictions_d_autres_entrees",
            {"dossier": str(dossier), "manifeste": emp, "attendue": empreinte_entrees},
        )
    lignes, index_vus = {}, set()
    for i, brut in enumerate(
        octets["predictions"].decode("utf-8").splitlines(), start=1
    ):
        if not brut.strip():
            continue
        try:
            l = K.lire_json_strict(brut)
        except ValueError as exc:
            raise Refus(
                REFUS_DONNEES,
                "ligne_de_prediction_illisible",
                {"dossier": str(dossier), "ligne": i, "erreur": str(exc)},
            ) from None
        pid = l.get("pair_id") if isinstance(l, dict) else None
        if pid not in test:
            raise Refus(
                REFUS_DONNEES,
                "identifiant_etranger_au_test",
                {"dossier": str(dossier), "ligne": i, "pair_id": pid},
            )
        if pid in lignes:
            raise Refus(
                REFUS_DONNEES,
                "identifiant_en_double_dans_les_predictions",
                {"dossier": str(dossier), "pair_id": pid},
            )
        defauts = [
            k
            for k, ok in (
                (
                    "index",
                    isinstance(l.get("index"), int)
                    and not isinstance(l.get("index"), bool),
                ),
                ("entree_sha256", isinstance(l.get("entree_sha256"), str)),
                ("invite_sha256", isinstance(l.get("invite_sha256"), str)),
                ("fin", l.get("fin") in FINS),
                ("sortie_brute", isinstance(l.get("sortie_brute"), str)),
                (
                    "jetons_sortie",
                    isinstance(l.get("jetons_sortie"), int)
                    and not isinstance(l.get("jetons_sortie"), bool),
                ),
                ("latence_s", _fini(l.get("latence_s")) and l["latence_s"] >= 0),
                (
                    "json",
                    "json" in l and (l["json"] is None or isinstance(l["json"], dict)),
                ),
            )
            if not ok
        ]
        if defauts:
            raise Refus(
                REFUS_DONNEES,
                "ligne_de_prediction_hors_format",
                {"dossier": str(dossier), "pair_id": pid, "champs": defauts},
            )
        if l["entree_sha256"] != empreinte_entree(test[pid]["messages"][:-1]):
            raise Refus(
                REFUS_DONNEES,
                "entree_differente_de_la_ligne_de_test",
                {"dossier": str(dossier), "pair_id": pid},
            )
        if l["index"] in index_vus:
            raise Refus(
                REFUS_DONNEES,
                "index_en_double_dans_les_predictions",
                {"dossier": str(dossier), "index": l["index"]},
            )
        index_vus.add(l["index"])
        lignes[pid] = l
    absents = sorted(set(test) - set(lignes))
    if absents:
        raise Refus(
            REFUS_DONNEES,
            "predictions_manquantes",
            {
                "dossier": str(dossier),
                "presentes": len(lignes),
                "attendues": len(test),
                "absentes": absents[:20],
            },
        )
    return {
        "dossier": str(dossier),
        "lignes": lignes,
        "manifeste": manifeste,
        "sha256": {k: sha256_octets(v) for k, v in octets.items()},
    }


def analyser(sortie_brute: str) -> tuple[Any, str | None]:
    """La sortie brute lue comme UN objet JSON strict (rien n'est réparé)."""
    try:
        objet = K.lire_json_strict(sortie_brute.strip())
    except ValueError as exc:
        return None, f"json_illisible : {exc}"[:200]
    if not isinstance(objet, dict):
        return None, "json_non_objet"
    return objet, None


# --- Contributions par ligne : des sommes, pour que le bootstrap ne recalcule que des rapports ------------------------

NON_FOURNI = object()


def _commun_forme(
    f: str, objet: Any, fin: str, json_predire: Any, schema=None
) -> tuple[dict, bool]:
    schema_ok = objet is not None and not K.erreurs_schema(objet, schema or SCHEMAS[f])
    exploitable = fin == "eos" and schema_ok
    desaccord = (
        0
        if json_predire is NON_FOURNI
        else int((json_predire is None) != (objet is None))
    )
    c = {
        "n": 1,
        f"fin_{fin}": 1,
        "json_strict": int(objet is not None),
        "schema_conforme": int(schema_ok),
        "exploitable": int(exploitable),
        "desaccord_json_predire": desaccord,
    }
    return c, exploitable


def _feuilles_extract(o: Any, exclude_nulls=False) -> Counter:
    """Feuilles (chemin, valeur) : rang gardé pour les expériences et les diplômes, multiensemble pour les listes de
    chaînes (missions, compétences, risk_flags)."""
    out: Counter = Counter()
    if not isinstance(o, dict):
        return out
    for i, e in enumerate(o.get("experiences") or []):
        if isinstance(e, dict):
            for k in ("title", "company", "start", "end", "duration_months"):
                if k in e and (not exclude_nulls or e[k] not in (None, "")):
                    out[
                        (
                            f"experiences[{i}].{k}",
                            json.dumps(norm(e[k]), ensure_ascii=False),
                        )
                    ] += 1
            for m in e.get("missions") or []:
                out[
                    (
                        f"experiences[{i}].missions[]",
                        json.dumps(norm(m), ensure_ascii=False),
                    )
                ] += 1
    for i, d in enumerate(o.get("education") or []):
        if isinstance(d, dict):
            for k, v in d.items():
                if exclude_nulls and v in (None, ""):
                    continue
                out[
                    (f"education[{i}].{k}", json.dumps(norm(v), ensure_ascii=False))
                ] += 1
    for cat, v in (
        (o.get("skills") or {}).items() if isinstance(o.get("skills"), dict) else []
    ):
        for x in v if isinstance(v, list) else []:
            out[(f"skills.{cat}[]", json.dumps(norm(x), ensure_ascii=False))] += 1
    if "total_experience_years" in o and (
        not exclude_nulls or o["total_experience_years"] is not None
    ):
        v = o["total_experience_years"]
        out[
            (
                "total_experience_years",
                json.dumps(round(float(v), 4) if _fini(v) else v),
            )
        ] += 1
    for x in o.get("risk_flags") or []:
        out[("risk_flags[]", json.dumps(norm(x), ensure_ascii=False))] += 1
    if "cv_free_text" in o:
        out[
            ("cv_free_text", json.dumps(norm(o["cv_free_text"]), ensure_ascii=False))
        ] += 1
    return out


def _famille(chemin: str) -> str:
    if ".missions[]" in chemin:
        return "missions"
    if chemin.startswith("experiences"):
        return "experiences_champs"
    if chemin.startswith("education"):
        return "formation"
    if chemin.startswith("skills"):
        return "competences"
    return chemin.split("[", 1)[0]


def contributions_extract(
    t: Mapping, cas: Mapping, objet: Any, exploitable: bool
) -> dict:
    real = t.get("source_id") == "reel_ia"
    ref = _feuilles_extract(t["reference"], exclude_nulls=real)
    pred = _feuilles_extract(objet, exclude_nulls=real) if exploitable else Counter()
    commun = ref & pred
    c = {
        "exact": int(
            exploitable and K.json_canonique(objet) == K.json_canonique(t["reference"])
        ),
        "feuilles_vp": sum(commun.values()),
        "feuilles_pred": sum(pred.values()),
        "feuilles_ref": sum(ref.values()),
    }
    for fam in (
        "missions",
        "experiences_champs",
        "formation",
        "competences",
        "total_experience_years",
        "risk_flags",
        "cv_free_text",
    ):
        sel = lambda cnt: Counter(
            {k: v for k, v in cnt.items() if _famille(k[0]) == fam}
        )  # noqa: E731
        r, p = sel(ref), sel(pred)
        c[f"{fam}_vp"], c[f"{fam}_pred"], c[f"{fam}_ref"] = (
            sum((r & p).values()),
            sum(p.values()),
            sum(r.values()),
        )
    return c


def _preuves(entrees: Sequence[Any], cas: Mapping) -> tuple[int, int, Counter]:
    """Chaque preuve contre le JSON du CV de l'entrée (ancrage_au_chemin : chemin existant, extrait de 8 à 240 caractères
    après NFKC, présent dans la valeur au chemin) ; raisons et types de preuve déclarés (« type », json_path par défaut)."""
    ok, raisons = 0, Counter()
    for e in entrees:
        e = e if isinstance(e, dict) else {}
        v = K.ancrage_au_chemin(e, cas["cv_json"])
        ok += v["ok"]
        raisons[v["reason"] or "ok"] += 1
        raisons[f"type:{e.get('type', 'json_path')}"] += 1
    return len(entrees), ok, raisons


def _types_de_l_offre(cas: Mapping, cle: str) -> dict:
    """Type de chaque critère, lu dans l'offre de l'entrée (v1.2 ; « sans_type » si l'offre n'en donne pas)."""
    return {
        norm(c.get("criterion")): str(c.get("type") or "sans_type")
        for c in (cas.get("offre") or {}).get(cle, [])
        if isinstance(c, dict)
    }


def _par_critere(liste: Any) -> dict:
    out = {}
    for x in liste if isinstance(liste, list) else []:
        if isinstance(x, dict) and isinstance(x.get("criterion"), str):
            out.setdefault(norm(x["criterion"]), x)
    return out


def contributions_mh(t: Mapping, cas: Mapping, objet: Any, exploitable: bool) -> dict:
    ref = t["reference"]
    pred = objet if exploitable else {}
    ref_c, pred_c = _par_critere(ref["must_have"]), _par_critere(pred.get("must_have"))
    c = {
        "phi_juste": int(exploitable and pred.get("phi") == ref["phi"]),
        "elim_vp": int(exploitable and pred.get("phi") == 0 and ref["phi"] == 0),
        "elim_fp": int(exploitable and pred.get("phi") == 0 and ref["phi"] == 1),
        "elim_fn": int(ref["phi"] == 0 and not (exploitable and pred.get("phi") == 0)),
        "coherence_phi": int(
            exploitable
            and pred.get("phi")
            == int(all(x.get("satisfied") is True for x in pred.get("must_have", [])))
        ),
        "criteres": len(ref_c),
        "criteres_absents": sum(k not in pred_c for k in ref_c),
        "criteres_inventes": sum(k not in ref_c for k in pred_c),
        "criteres_justes": 0,
        "sat_vp": 0,
        "sat_fp": 0,
        "sat_fn": 0,
        "preuves": 0,
        "preuves_valides": 0,
        "affirmations": 0,
        "affirmations_sans_preuve": 0,
    }
    types = _types_de_l_offre(cas, "must_have")
    for k, r in ref_c.items():
        p = pred_c.get(k)
        s = p.get("satisfied") if isinstance(p, dict) else None
        c["criteres_justes"] += s is r["satisfied"]
        ty = types.get(k, "sans_type")
        c[f"type_{ty}_n"] = c.get(f"type_{ty}_n", 0) + 1
        c[f"type_{ty}_justes"] = c.get(f"type_{ty}_justes", 0) + (s is r["satisfied"])
        c["sat_vp"] += s is True and r["satisfied"] is True
        c["sat_fp"] += s is True and r["satisfied"] is False
        c["sat_fn"] += r["satisfied"] is True and s is not True
    raisons: Counter = Counter()
    for p in pred_c.values():
        n, ok, rs = _preuves(p.get("evidence") or [], cas)
        c["preuves"] += n
        c["preuves_valides"] += ok
        raisons += rs
        if p.get("satisfied") is True:
            c["affirmations"] += 1
            c["affirmations_sans_preuve"] += ok == 0
    c.update({f"raison_{k}": v for k, v in raisons.items()})
    return c


def contributions_nh(t: Mapping, cas: Mapping, objet: Any, exploitable: bool) -> dict:
    ref = t["reference"]
    pred = objet if exploitable else {}
    ref_c, pred_c = (
        _par_critere(ref["nice_to_have"]),
        _par_critere(pred.get("nice_to_have")),
    )
    ng = pred.get("n_gaps") if exploitable else None
    pire = max(ref["n_gaps"], len(ref_c) - ref["n_gaps"])
    c = {
        "n_gaps_juste": int(ng == ref["n_gaps"]),
        "n_gaps_erreur": abs(ng - ref["n_gaps"]) if isinstance(ng, int) else pire,
        "coherence_n_gaps": int(
            exploitable
            and ng
            == sum(x.get("missing") is True for x in pred.get("nice_to_have", []))
        ),
        "criteres": len(ref_c),
        "criteres_absents": sum(k not in pred_c for k in ref_c),
        "criteres_inventes": sum(k not in ref_c for k in pred_c),
        "statut_juste": 0,
        "manq_vp": 0,
        "manq_fp": 0,
        "manq_fn": 0,
        "score_juste": 0,
        "score_erreur": 0.0,
        "preuves": 0,
        "preuves_valides": 0,
        "affirmations": 0,
        "affirmations_sans_preuve": 0,
    }
    types = _types_de_l_offre(cas, "nice_to_have")
    for k, r in ref_c.items():
        p = pred_c.get(k) if isinstance(pred_c.get(k), dict) else {}
        m, s = p.get("missing"), p.get("score")
        c["statut_juste"] += m is r["missing"]
        ty = types.get(k, "sans_type")
        c[f"type_{ty}_n"] = c.get(f"type_{ty}_n", 0) + 1
        c[f"type_{ty}_justes"] = c.get(f"type_{ty}_justes", 0) + (m is r["missing"])
        c["manq_vp"] += m is True and r["missing"] is True
        c["manq_fp"] += m is True and r["missing"] is False
        c["manq_fn"] += r["missing"] is True and m is not True
        e = abs(s - r["score"]) if _fini(s) else 1.0
        c["score_juste"] += e <= TOLERANCE_SCORE
        c["score_erreur"] += e
    raisons: Counter = Counter()
    for p in pred_c.values():
        n, ok, rs = _preuves(p.get("evidence") or [], cas)
        c["preuves"] += n
        c["preuves_valides"] += ok
        raisons += rs
        if p.get("missing") is False:
            c["affirmations"] += 1
            c["affirmations_sans_preuve"] += ok == 0
    c.update({f"raison_{k}": v for k, v in raisons.items()})
    return c


def r_predit(objet: Any, exploitable: bool) -> float | None:
    return float(objet["r"]) if exploitable and _fini(objet.get("r")) else None


def contributions_rerank(
    t: Mapping, cas: Mapping, objet: Any, exploitable: bool
) -> dict:
    ref_r = float(t["reference"]["r"])
    r = r_predit(objet, exploitable)
    e = abs(r - ref_r) if r is not None else max(ref_r, 1.0 - ref_r)
    carte = objet.get("evidence_map") if exploitable else []
    n, ok, raisons = _preuves(carte or [], cas)
    c = {
        "r_erreur": e,
        "r_juste": int(r is not None and e <= TOLERANCE_R),
        "decision_juste": int(r is not None and (r == 0) == (ref_r == 0)),
        "preuves": n,
        "preuves_valides": ok,
        "affirmations": n,
        "affirmations_sans_preuve": n - ok,
    }
    c.update({f"raison_{k}": v for k, v in raisons.items()})
    return c


CONTRIBUTIONS = {
    "extract": contributions_extract,
    "mh": contributions_mh,
    "nh": contributions_nh,
    "rerank": contributions_rerank,
}


def contributions(
    f: str,
    t: Mapping,
    cas: Mapping,
    sortie_brute: str,
    fin: str,
    json_predire: Any = NON_FOURNI,
) -> dict:
    """Les sommes d'une ligne ; « json_predire » : le champ json de predire.py, comparé à la lecture stricte d'ici."""
    objet, _ = analyser(sortie_brute)
    c, exploitable = _commun_forme(
        f, objet, fin, json_predire, t.get("response_schema")
    )
    c.update(CONTRIBUTIONS[f](t, cas, objet, exploitable))
    return c


# --- Classement par offre (Rerank) ---------------------------------------------------------------------------------------


def tau_b(x: Sequence[float], y: Sequence[float]) -> float | None:
    """Tau-b de Kendall ; None si la référence y est constante ; 0 si la prédiction x est constante (aucun ordre)."""
    n = len(x)
    c = d = tx = ty = 0
    for i in range(n):
        for j in range(i + 1, n):
            a, b = (x[i] > x[j]) - (x[i] < x[j]), (y[i] > y[j]) - (y[i] < y[j])
            if a == 0 and b == 0:
                continue
            if a == 0:
                tx += 1
            elif b == 0:
                ty += 1
            elif a == b:
                c += 1
            else:
                d += 1
    n0x, n0y = c + d + ty, c + d + tx  # pairs not tied in x, pairs not tied in y
    if n0y == 0:
        return None
    if n0x == 0:
        return 0.0
    return (c - d) / math.sqrt(n0x * n0y)


def ndcg(pred: Sequence[float], gains: Sequence[float]) -> float | None:
    """NDCG sur toute la liste ; ex aequo de la prédiction rangés de la façon la plus défavorable ; None si aucun gain."""
    ideal = sorted(gains, reverse=True)
    idcg = sum(g / math.log2(i + 2) for i, g in enumerate(ideal))
    if idcg <= 0:
        return None
    ordre = sorted(range(len(pred)), key=lambda i: (-pred[i], gains[i]))
    return sum(gains[i] / math.log2(k + 2) for k, i in enumerate(ordre)) / idcg


def classement_offre(pred: Sequence[float], ref: Sequence[float]) -> dict:
    """Une offre et ses CV du test : prédiction absente = -1 (rang le plus bas). Offre sans information d'ordre (référence
    constante) : comptée à part, hors des moyennes."""
    if len(set(ref)) < 2:
        return {
            "offres": 1,
            "offres_sans_ordre": 1,
            "offres_ordonnees": 0,
            "tau_somme": 0.0,
            "top1": 0,
            "ndcg_somme": 0.0,
        }
    t = tau_b(pred, ref)
    meilleurs_ref = {i for i, v in enumerate(ref) if v == max(ref)}
    meilleurs_pred = {i for i, v in enumerate(pred) if v == max(pred)}
    g = ndcg(pred, ref)
    return {
        "offres": 1,
        "offres_sans_ordre": 0,
        "offres_ordonnees": 1,
        "tau_somme": t or 0.0,
        "top1": int(meilleurs_pred <= meilleurs_ref),
        "ndcg_somme": g if g is not None else 0.0,
    }


# --- Métriques ---------------------------------------------------------------------------------------------------------------


def _q(a: float, b: float) -> float | None:
    return a / b if b else None


def _f1(vp: float, fp: float, fn: float) -> dict:
    p, r = _q(vp, vp + fp), _q(vp, vp + fn)
    return {
        "precision": p,
        "rappel": r,
        "f1": (2 * p * r / (p + r))
        if p is not None and r is not None and p + r > 0
        else (0.0 if p is not None and r is not None else None),
    }


def _entier(x: float) -> int | float:
    return int(x) if isinstance(x, float) and x.is_integer() else x


def metriques(f: str, s: Mapping[str, float]) -> dict:
    """Les métriques d'un rôle à partir des sommes ; les comptes sont rendus en entiers."""
    s = {
        k: (_entier(v) if not k.endswith(("_erreur", "_somme")) else v)
        for k, v in s.items()
    }
    n = s.get("n", 0)
    m = {
        "lignes": n,
        "fins": {k: s.get(f"fin_{k}", 0) for k in FINS},
        "json_strict": _q(s.get("json_strict", 0), n),
        "schema_conforme": _q(s.get("schema_conforme", 0), n),
        "exploitable": _q(s.get("exploitable", 0), n),
        "desaccords_json_avec_predire": s.get("desaccord_json_predire", 0),
    }
    if f == "extract":
        p, r = (
            _q(s["feuilles_vp"], s["feuilles_pred"]),
            _q(s["feuilles_vp"], s["feuilles_ref"]),
        )
        m.update(
            {
                "f1_feuilles": (2 * p * r / (p + r)) if p and r else 0.0,
                "precision_feuilles": p,
                "rappel_feuilles": r,
                "exactitude_objet": _q(s["exact"], n),
            }
        )
        for fam in (
            "missions",
            "experiences_champs",
            "formation",
            "competences",
            "total_experience_years",
            "risk_flags",
            "cv_free_text",
        ):
            vp, pr, rf = (
                s.get(f"{fam}_vp", 0),
                s.get(f"{fam}_pred", 0),
                s.get(f"{fam}_ref", 0),
            )
            pp, rr = _q(vp, pr), _q(vp, rf)
            m[f"f1_{fam}"] = (
                (2 * pp * rr / (pp + rr))
                if pp and rr
                else (None if not rf and not pr else 0.0)
            )
    elif f == "mh":
        m.update(
            {
                "exactitude_phi": _q(s["phi_juste"], n),
                "elimination": _f1(s["elim_vp"], s["elim_fp"], s["elim_fn"]),
                "coherence_phi": _q(s["coherence_phi"], n),
                "criteres": s["criteres"],
                "exactitude_criteres": _q(s["criteres_justes"], s["criteres"]),
                "satisfait": _f1(s["sat_vp"], s["sat_fp"], s["sat_fn"]),
                "criteres_absents": s["criteres_absents"],
                "criteres_inventes": s["criteres_inventes"],
            }
        )
    elif f == "nh":
        m.update(
            {
                "exactitude_n_gaps": _q(s["n_gaps_juste"], n),
                "erreur_absolue_moyenne_n_gaps": _q(s["n_gaps_erreur"], n),
                "coherence_n_gaps": _q(s["coherence_n_gaps"], n),
                "criteres": s["criteres"],
                "exactitude_statut": _q(s["statut_juste"], s["criteres"]),
                "manquant": _f1(s["manq_vp"], s["manq_fp"], s["manq_fn"]),
                "exactitude_score": _q(s["score_juste"], s["criteres"]),
                "erreur_absolue_moyenne_score": _q(s["score_erreur"], s["criteres"]),
                "criteres_absents": s["criteres_absents"],
                "criteres_inventes": s["criteres_inventes"],
            }
        )
    else:
        m.update(
            {
                "erreur_absolue_moyenne_r": _q(s["r_erreur"], n),
                "exactitude_r": _q(s["r_juste"], n),
                "exactitude_decision": _q(s["decision_juste"], n),
                "offres": s.get("offres", 0),
                "offres_ordonnees": s.get("offres_ordonnees", 0),
                "offres_sans_ordre": s.get("offres_sans_ordre", 0),
                "tau_kendall_moyen": _q(
                    s.get("tau_somme", 0), s.get("offres_ordonnees", 0)
                ),
                "top1": _q(s.get("top1", 0), s.get("offres_ordonnees", 0)),
                "ndcg_moyen": _q(s.get("ndcg_somme", 0), s.get("offres_ordonnees", 0)),
            }
        )
    if f != "extract":
        m.update(
            {
                "preuves": s.get("preuves", 0),
                "preuves_valides_43": _q(
                    s.get("preuves_valides", 0), s.get("preuves", 0)
                ),
                "affirmations": s.get("affirmations", 0),
                "part_affirmations_sans_preuve": _q(
                    s.get("affirmations_sans_preuve", 0), s.get("affirmations", 0)
                ),
                "raisons_43": {
                    k[len("raison_") :]: v
                    for k, v in s.items()
                    if k.startswith("raison_") and not k.startswith("raison_type:")
                },
                "types_de_preuve": {
                    k[len("raison_type:") :]: v
                    for k, v in s.items()
                    if k.startswith("raison_type:")
                },
            }
        )
    if f in ("mh", "nh"):
        types = sorted(
            {
                k[len("type_") : -len("_n")]
                for k in s
                if k.startswith("type_") and k.endswith("_n")
            }
        )
        m["exactitude_par_type"] = {
            ty: _q(s.get(f"type_{ty}_justes", 0), s[f"type_{ty}_n"]) for ty in types
        }
        m["criteres_par_type"] = {ty: s[f"type_{ty}_n"] for ty in types}
    return m


def _plat(m: Mapping, prefixe: str = "") -> dict:
    out = {}
    for k, v in m.items():
        if isinstance(v, dict):
            out.update(_plat(v, f"{prefixe}{k}."))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out[f"{prefixe}{k}"] = v
    return out


def _sommer(
    parties: Sequence[Mapping[str, float]], poids: Sequence[int] | None = None
) -> dict:
    s: dict = defaultdict(float)
    for i, c in enumerate(parties):
        w = 1 if poids is None else poids[i]
        if w:
            for k, v in c.items():
                s[k] += w * v
    return dict(s)


def quantile(valeurs: Sequence[float], q: float) -> float:
    v = sorted(valeurs)
    h = (len(v) - 1) * q
    b = math.floor(h)
    return v[b] + (h - b) * (v[min(b + 1, len(v) - 1)] - v[b])


# --- Évaluation -------------------------------------------------------------------------------------------------------------


def contributions_par_groupe(
    f: str, test: Mapping, lignes_pred: Mapping[str, Mapping]
) -> dict[str, dict]:
    """Par groupe (composante CV-offre) : les sommes des lignes du rôle, et pour Rerank le classement de chaque offre."""
    par = defaultdict(list)
    offres = defaultdict(lambda: {"pred": [], "ref": [], "groupe": None})
    for pid, t in sorted(test["lignes"].items()):
        if t["fonction"] != f:
            continue
        p = lignes_pred[pid]
        cas = (
            test["cas"].get(t["cv_id"], {})
            if f == "extract"
            else test["cas"][t["cv_id"]]
        )  # Extract: no input JSON needed
        par[t["groupe"]].append(
            contributions(f, t, cas, p["sortie_brute"], p["fin"], p.get("json"))
        )
        if f == "rerank":
            objet, _ = analyser(p["sortie_brute"])
            exploitable = (
                p["fin"] == "eos"
                and objet is not None
                and not K.erreurs_schema(objet, t.get("response_schema") or SCHEMAS[f])
            )
            r = r_predit(objet, exploitable)
            o = offres[t["offer_id"]]
            o["pred"].append(-1.0 if r is None else r)
            o["ref"].append(float(t["reference"]["r"]))
            o["groupe"] = t["groupe"]
    for o in offres.values():
        par[o["groupe"]].append(classement_offre(o["pred"], o["ref"]))
    return {g: _sommer(cs) for g, cs in par.items()}


def bootstrap(
    par_groupe: Mapping[str, Mapping[str, dict]],
    f: str,
    groupes: Sequence[str],
    graine: int = GRAINE_BOOTSTRAP,
    tirages: int = TIRAGES_BOOTSTRAP,
    paires: Sequence[tuple[str, str]] = (("affine", "base"),),
) -> dict:
    """IC à 95 % par percentiles, groupes tirés avec remise ; mêmes tirages pour tous les modèles et témoins, donc des
    différences appariées (a − b pour chaque paire demandée dont les deux membres sont présents)."""
    rng = random.Random(f"{graine}|{f}")
    modeles = list(par_groupe)
    paires = [(x, y) for x, y in paires if x in par_groupe and y in par_groupe]
    valeurs = {m: defaultdict(list) for m in modeles}
    diffs = {f"{x}-{y}": defaultdict(list) for x, y in paires}
    for _ in range(tirages):
        compte = Counter(rng.choice(groupes) for _ in groupes)
        poids = [compte.get(g, 0) for g in groupes]
        plats = {}
        for m in modeles:
            plats[m] = _plat(
                metriques(
                    f, _sommer([par_groupe[m].get(g, {}) for g in groupes], poids)
                )
            )
            for k, v in plats[m].items():
                valeurs[m][k].append(v)
        for x, y in paires:
            for k in plats[x]:
                if k in plats[y]:
                    diffs[f"{x}-{y}"][k].append(plats[x][k] - plats[y][k])
    a = (1 - NIVEAU_INTERVALLE) / 2

    def ic(v):
        return [quantile(v, a), quantile(v, 1 - a)] if len(v) == tirages else None

    return {
        "ic95": {m: {k: ic(v) for k, v in valeurs[m].items()} for m in modeles},
        "differences_ic95": {
            d: {k: ic(v) for k, v in dv.items()} for d, dv in diffs.items()
        },
    }


def evaluer(
    test: Mapping, predictions: Mapping[str, Mapping], tirages: int = TIRAGES_BOOTSTRAP
) -> dict:
    roles = {}
    for f in ROLES:
        if not any(t["fonction"] == f for t in test["lignes"].values()):
            continue
        par_groupe = {
            m: contributions_par_groupe(f, test, predictions[m]["lignes"])
            for m in predictions
        }
        groupes = sorted({g for pg in par_groupe.values() for g in pg})
        points = {
            m: metriques(f, _sommer(list(pg.values()))) for m, pg in par_groupe.items()
        }
        b = (
            bootstrap(par_groupe, f, groupes, tirages=tirages)
            if len(groupes) > 1
            else {"ic95": {m: {} for m in par_groupe}, "differences_ic95": {}}
        )
        pr = PREMIER_RANG[f]
        roles[f] = {
            "premier_rang": pr,
            "sens": "plus_bas_meilleur"
            if pr in PLUS_BAS_MEILLEUR
            else "plus_haut_meilleur",
            "groupes_bootstrap": len(groupes),
            "ic_non_estime_si_un_seul_groupe": len(groupes) < 2,
            "modeles": points,
            "ic95": b["ic95"],
            "difference_affine_moins_base": (
                {
                    k: _plat(points["affine"])[k] - v
                    for k, v in _plat(points["base"]).items()
                    if k in _plat(points["affine"])
                }
                if {"base", "affine"} <= set(points)
                else None
            ),
            "difference_affine_moins_base_ic95": b["differences_ic95"].get(
                "affine-base"
            ),
        }
    return roles


def evaluer_par_source(
    test: Mapping, predictions: Mapping[str, Mapping], tirages: int = TIRAGES_BOOTSTRAP
) -> dict:
    resultats = {}
    for source in sorted({t["source_id"] for t in test["lignes"].values()}):
        sous = {
            **test,
            "lignes": {
                pid: t for pid, t in test["lignes"].items() if t["source_id"] == source
            },
        }
        resultats[source] = {
            "effectifs": dict(Counter(t["fonction"] for t in sous["lignes"].values())),
            "roles": evaluer(sous, predictions, tirages=tirages),
        }
    return resultats


def real_reference_coverage(test):
    rows = [
        t
        for t in test["lignes"].values()
        if t.get("source_id") == "reel_ia" and t["fonction"] == "extract"
    ]
    dates = Counter()
    for t in rows:
        for e in t["reference"]["experiences"]:
            for side in ("start", "end"):
                dates[side + ":" + e["date_precision"][side]] += 1
    return {
        "extract_rows": len(rows),
        "complete_timelines": sum(
            t["reference"]["temporal_analysis_complete"] for t in rows
        ),
        "partial_timelines": sum(
            not t["reference"]["temporal_analysis_complete"] for t in rows
        ),
        "date_precision_counts": dict(dates),
        "unknown_nulls_excluded_from_real_f1": True,
        "unknown_empty_strings_excluded_from_real_f1": True,
        "interpretation": "Agreement with machine references only; no human accuracy claim. Null agreement is not counted as a known fact.",
    }


def resume(r: Mapping) -> str:
    lignes = [
        "# Évaluation quatre rôles : résumé",
        "",
        *[f"- {a}" for a in AVERTISSEMENTS],
        "",
        f"Test `{r['empreintes']['test'][:16]}…`, entrées `{r['empreintes']['entrees_du_test'][:16]}…`. Aucun score agrégé.",
        "",
    ]
    for f, v in r["roles"].items():
        pr = v["premier_rang"]
        lignes.append(
            f"## {f} — premier rang : {pr} ({v['sens']}, {v['groupes_bootstrap']} groupes)"
        )
        for m in MODELES:
            if m in v["modeles"]:
                val, ic = _plat(v["modeles"][m]).get(pr), v["ic95"][m].get(pr)
                lignes.append(
                    f"- {m} : {val} (IC 95 % {ic}) ; exploitables {v['modeles'][m]['exploitable']} ; fins {v['modeles'][m]['fins']}"
                )
        if v.get("difference_affine_moins_base"):
            lignes.append(
                f"- affiné − base : {v['difference_affine_moins_base'].get(pr)} (IC 95 % {v['difference_affine_moins_base_ic95'].get(pr)})"
            )
        lignes.append("")
    for source, valeur in r.get("par_source", {}).items():
        lignes.append(f"## Source {source}")
        for f, v in valeur["roles"].items():
            pr = v["premier_rang"]
            lignes.append(
                f"- {f}: "
                + "; ".join(f"{m}={_plat(x).get(pr)}" for m, x in v["modeles"].items())
            )
    return "\n".join(lignes) + "\n"


# --- Gel ---------------------------------------------------------------------------------------------------------------------


def lire_gel(chemin: Path) -> dict[str, str]:
    if not Path(chemin).is_file():
        raise Refus(REFUS_ENVIRONNEMENT, "gel_absent", str(chemin))
    gel = {}
    for ligne in Path(chemin).read_text(encoding="utf-8").splitlines():
        m = re.fullmatch(r"([0-9a-f]{64})  (\S.*)", ligne.strip())
        if m:
            gel[m.group(2)] = m.group(1)
    return gel


def verifier_gel(
    chemin_gel: Path, fichiers: Mapping[str, Path] = FICHIERS_GELES
) -> dict:
    gel = lire_gel(chemin_gel)
    for nom, chemin in fichiers.items():
        if nom not in gel:
            raise Refus(REFUS_ENVIRONNEMENT, "fichier_absent_du_gel", nom)
        if not Path(chemin).is_file() or sha256_fichier(chemin) != gel[nom]:
            raise Refus(
                REFUS_ENVIRONNEMENT,
                "fichier_different_du_gel",
                {"fichier": nom, "gel": gel[nom]},
            )
    return {
        "fichier": str(chemin_gel),
        "sha256": sha256_fichier(chemin_gel),
        "verifies": sorted(fichiers),
    }


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--test",
        required=True,
        type=Path,
        help="test scellé local, avec les réponses de référence",
    )
    p.add_argument("--test-sha256", required=True)
    p.add_argument("--predictions-base", required=True, type=Path)
    p.add_argument("--predictions-affine", required=True, type=Path)
    p.add_argument(
        "--empreinte-entrees",
        required=True,
        help="SHA-256 de entrees_test.jsonl (celui du scellement)",
    )
    p.add_argument(
        "--sortie", required=True, type=Path, help="dossier créé ici ; jamais réutilisé"
    )
    p.add_argument("--gel", type=Path, default=ICI / NOM_GEL)
    a = p.parse_args(argv)
    try:
        for nom, v in (
            ("--test-sha256", a.test_sha256),
            ("--empreinte-entrees", a.empreinte_entrees),
        ):
            if not re.fullmatch(r"[0-9a-f]{64}", v):
                raise Refus(REFUS_ENVIRONNEMENT, "empreinte_mal_formee", nom)
        if a.sortie.exists():
            raise Refus(REFUS_ENVIRONNEMENT, "sortie_existante", str(a.sortie))
        gel = verifier_gel(a.gel)
        test = lire_test(a.test, a.test_sha256)
        preds = {
            "base": charger_predictions(
                a.predictions_base,
                test["lignes"],
                NATURES_MODELE["base"],
                a.empreinte_entrees,
            ),
            "affine": charger_predictions(
                a.predictions_affine,
                test["lignes"],
                NATURES_MODELE["affine"],
                a.empreinte_entrees,
            ),
        }
        ecarts = [
            pid
            for pid in test["lignes"]
            if preds["base"]["lignes"][pid]["invite_sha256"]
            != preds["affine"]["lignes"][pid]["invite_sha256"]
        ]
        if ecarts:
            raise Refus(
                REFUS_DONNEES, "invites_differentes_entre_base_et_affine", ecarts[:20]
            )
        roles = (
            evaluer(test, preds)
            if len({t["source_id"] for t in test["lignes"].values()}) == 1
            else {}
        )
        par_source = evaluer_par_source(test, preds)
    except Refus as r:
        print(f"REFUS {r.code} {r}", file=sys.stderr)
        return r.code
    resultat = {
        "version": VERSION,
        "avertissements": list(AVERTISSEMENTS),
        "gel": gel,
        "score_agrege": None,
        "empreintes": {
            "test": test["sha256"],
            "entrees_du_test": a.empreinte_entrees,
            "predictions": {m: v["sha256"] for m, v in preds.items()},
            "specification": {"synthetic": SPEC_SHA256, "real": REAL_SPEC_SHA256},
        },
        "effectifs": test["effectifs"],
        "groupes": len(test["groupes"]),
        "references_extract_dans_les_entrees": test[
            "references_extract_dans_les_entrees"
        ],
        "bootstrap": {
            "graine": GRAINE_BOOTSTRAP,
            "tirages": TIRAGES_BOOTSTRAP,
            "niveau": NIVEAU_INTERVALLE,
            "unite": "composante connexe des CV, des candidats et des offres (cv_id, candidate_id, offer_id)",
        },
        "adaptateur_partiel": bool(
            re.search(
                r"checkpoint-\d+",
                str(
                    (preds["affine"]["manifeste"].get("modele") or {}).get("adaptateur")
                ),
            )
        ),
        "roles": roles,
        "par_source": par_source,
        "real_reference_coverage": real_reference_coverage(test),
    }
    a.sortie.mkdir(parents=True)
    (a.sortie / NOM_RESULTATS).write_text(
        json.dumps(resultat, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    (a.sortie / NOM_RESUME).write_text(resume(resultat), encoding="utf-8")
    print(
        json.dumps(
            {
                f: {
                    m: _plat(v["modeles"][m]).get(v["premier_rang"])
                    for m in v["modeles"]
                }
                for f, v in roles.items()
            },
            ensure_ascii=False,
        )
    )
    return OK


if __name__ == "__main__":
    raise SystemExit(main())
