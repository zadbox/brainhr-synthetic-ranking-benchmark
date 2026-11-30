#!/usr/bin/env python3
"""Témoins triviaux et de forme « quatre rôles », figés avant toute prédiction (GEL_SHA256.txt), script séparé de
l'évaluateur, dont il réutilise les métriques sans les modifier. Version 2, pour la v4 (spécification v1.2).

  python3 -I -B temoins_quatre_roles.py validation --train TRAIN.jsonl --jeu VALIDATION.jsonl --sortie NOUVEAU.json
  python3 -I -B temoins_quatre_roles.py test --train TRAIN.jsonl --test TEST.jsonl --test-sha256 H \\
      --predictions-affine DOSSIER --empreinte-entrees H --resultats RESULTATS_EVALUATEUR.json --sortie NOUVEAU.json

Les paramètres des témoins (majorités, constantes de r) viennent de l'entraînement seul ; rien n'est ajusté sur la
validation ni sur le test. Le mode « validation » ne lit pas le test. Le mode « test » tourne APRÈS l'évaluateur gelé :
il vérifie que les résultats lus sont ceux du même test, des mêmes entrées et des mêmes prédictions de l'affiné, calcule
les témoins sur le test, les différences appariées affiné − témoin (mêmes tirages de groupes) et applique la règle de
lecture pré-enregistrée (PREENREGISTREMENT.md, § 3), telle quelle.

Témoins (aucune preuve citée ; leurs métriques de preuve ne sont pas lues) :
  - majorite : la valeur la plus fréquente de l'entraînement, champ par champ et par type de critère (phi ; satisfied par
    type MH ; missing et score par type NH ; n_gaps) ; pour Rerank, la médiane de r à l'entraînement ;
  - tout_satisfait : tous les critères MH satisfaits (phi = 1), tous les NH à 1 (aucun manquant), r = 1 ;
  - lexical : « recherche lexicale des critères dans le texte du CV ». Le texte du CV est le JSON certifié donné au modèle,
    toutes ses feuilles jointes (la seule forme du CV dans l'entrée). Un critère à terme (technical_skill, certification,
    job_title, domain_experience, education avec domaine) est satisfait si l'un de ses termes (les clés de
    synonymes_declares mentionnées dans le critère, et leurs synonymes déclarés) est mentionné au sens du § 1.2 de
    REGLES_V4.md, quels que soient le lieu, le niveau de pratique, la négation, la durée ou le niveau ; experience : la
    durée du CV, round(12 × total_experience_years), atteint le minimum lu dans le critère, sans la marge de 15 % ;
    education sans domaine : une formation au moins ; language : un mot du critère (4 lettres ou plus) figure dans une
    entrée de skills.languages, niveau ignoré. NH : 1 si satisfait ainsi, sinon 0. Rerank : la part des critères MH et NH
    satisfaits ainsi ;
  - r_constant (Rerank) : la moyenne de r à l'entraînement ;
  - r_nb_competences (Rerank) : la part des critères technical_skill et certification de l'offre (MH et NH) dont un terme
    est mentionné dans le CV.
Codes de sortie : 0 écrit ; 3 refus des données ; 5 refus de l'environnement (sortie existante, gel, évaluation différente).
"""

from __future__ import annotations

import argparse
import json
import re
import statistics
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

ICI = Path(__file__).resolve().parent
sys.path.insert(0, str(ICI))
import evaluer_quatre_roles as E  # noqa: E402

TEMOINS = {
    "extract": (),
    "mh": ("majorite", "tout_satisfait", "lexical"),
    "nh": ("majorite", "tout_satisfait", "lexical"),
    "rerank": (
        "majorite",
        "tout_satisfait",
        "lexical",
        "r_constant",
        "r_nb_competences",
        "r_longueur_cv",
    ),
}
DUREE = re.compile(
    r"(\d+)\s*\+?\s*(années|année|ans|an|years|year|mois|months|month)\b"
)
A_TERME = ("technical_skill", "certification", "job_title", "domain_experience")


def N(s: str) -> str:
    """REGLES_V4.md § 1.1 : NFKC, caractères Cf retirés, casefold."""
    return "".join(
        ch
        for ch in unicodedata.normalize("NFKC", s)
        if unicodedata.category(ch) != "Cf"
    ).casefold()


def _mot(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def mentionne(terme: str, texte: str) -> bool:
    """REGLES_V4.md § 1.2 : une occurrence de N(terme) dans N(texte), bornée par des caractères qui ne sont pas de mot."""
    t, s = N(terme), N(texte)
    if not t:
        return False
    i = s.find(t)
    while i >= 0:
        if (i == 0 or not _mot(s[i - 1])) and (
            i + len(t) == len(s) or not _mot(s[i + len(t)])
        ):
            return True
        i = s.find(t, i + 1)
    return False


def texte_cv(cas: Mapping) -> str:
    return "\n".join(E.K.feuilles(cas["cv_json"]))


def termes(critere: str, offre: Mapping) -> list[str]:
    syn = offre.get("synonymes_declares") or {}
    cles = [k for k in syn if mentionne(k, critere)]
    return [x for k in cles for x in [k] + list(syn.get(k) or [])]


def mois_exiges(critere: str) -> int | None:
    m = DUREE.search(N(critere))
    if not m:
        return None
    return int(m.group(1)) * (1 if m.group(2).startswith(("mois", "month")) else 12)


def satisfait_lexical(c: Mapping, cas: Mapping) -> bool:
    ty, crit, cv, texte = c.get("type"), c["criterion"], cas["cv_json"], texte_cv(cas)
    ts = termes(crit, cas["offre"])
    if ty == "unspecified":
        stop = {
            "dans",
            "avec",
            "pour",
            "sans",
            "minimum",
            "experience",
            "experiences",
            "maitrise",
            "connaissance",
            "connaissances",
            "capacite",
            "competence",
            "competences",
            "professionnel",
            "professionnelle",
            "courant",
            "courante",
            "excellente",
            "parfaite",
        }
        words = [
            w for w in re.findall(r"\w+", N(crit)) if len(w) >= 4 and w not in stop
        ]
        return (
            bool(words) and sum(mentionne(w, texte) for w in words) / len(words) >= 0.5
        )
    if ty == "experience":
        m = mois_exiges(crit)
        an = cv.get("total_experience_years")
        return m is not None and isinstance(an, (int, float)) and round(12 * an) >= m
    if ty == "language":
        mots = [w for w in re.findall(r"\w+", N(crit)) if len(w) >= 4]
        return any(
            w in N(x)
            for x in (cv.get("skills") or {}).get("languages", [])
            for w in mots
        )
    if ty == "education" and not ts:
        return bool(cv.get("education"))
    return any(mentionne(x, texte) for x in ts)


def parametres(train: Path, source: str | None = None) -> dict:
    """Majorités et constantes, sur l'entraînement seul."""
    t = E.lire_test(train, E.sha256_fichier(train))
    phi, sat, manq, score, ng, rs, xs = Counter(), {}, {}, {}, Counter(), [], []
    for l in t["lignes"].values():
        if source is not None and l.get("source_id") != source:
            continue
        r = l["reference"]
        if l["fonction"] in ("mh", "nh"):
            offre = t["cas"][l["cv_id"]]["offre"]
        if l["fonction"] == "mh":
            phi[r["phi"]] += 1
            types = {
                m["criterion"]: m.get("type") or "sans_type"
                for m in offre.get("must_have", [])
            }
            for m in r["must_have"]:
                sat.setdefault(types.get(m["criterion"], "sans_type"), Counter())[
                    m["satisfied"]
                ] += 1
        elif l["fonction"] == "nh":
            ng[r["n_gaps"]] += 1
            types = {
                m["criterion"]: m.get("type") or "sans_type"
                for m in offre.get("nice_to_have", [])
            }
            for m in r["nice_to_have"]:
                ty = types.get(m["criterion"], "sans_type")
                manq.setdefault(ty, Counter())[m["missing"]] += 1
                score.setdefault(ty, Counter())[m["score"]] += 1
        elif l["fonction"] == "rerank":
            rs.append(float(r["r"]))
            xs.append(len(texte_cv(t["cas"][l["cv_id"]])))

    def mode(c: Counter, defaut):
        """La valeur la plus fréquente (ex aequo : la plus petite en texte) ; « defaut » si l'entraînement n'en a aucune."""
        return (
            sorted(c.items(), key=lambda kv: (-kv[1], str(kv[0])))[0][0]
            if c
            else defaut
        )

    mx = statistics.fmean(xs) if xs else 0.0
    my = statistics.fmean(rs) if rs else 0.0
    variance = sum((x - mx) ** 2 for x in xs)
    slope = (
        sum((x - mx) * (y - my) for x, y in zip(xs, rs)) / variance if variance else 0.0
    )
    return {
        "train_sha256": t["sha256"],
        "phi": mode(phi, 0),
        "satisfied_par_type": {k: mode(v, False) for k, v in sorted(sat.items())},
        "missing_par_type": {k: mode(v, True) for k, v in sorted(manq.items())},
        "score_par_type": {k: mode(v, 0.0) for k, v in sorted(score.items())},
        "n_gaps": mode(ng, 0),
        "r_majorite": round(statistics.median(rs), 4) if rs else 0.0,
        "r_constant": round(statistics.fmean(rs), 4) if rs else 0.0,
        "effectifs_train": dict(
            Counter(
                l["fonction"]
                for l in t["lignes"].values()
                if source is None or l.get("source_id") == source
            )
        ),
        "r_longueur_cv": {
            "slope": slope,
            "intercept": my - slope * mx,
            "n": len(xs),
            "feature": "characters in scalar leaves of CV_JSON; OLS on same-source train only; prediction clipped0..1",
        },
        "texte": "sur l'entraînement seul ; un type absent de l'entraînement : non satisfait, manquant, score 0",
    }


def _rerank(r: float, cas: Mapping) -> dict:
    """Une réponse Rerank conforme au schéma (sinon elle ne serait pas exploitable) ; sa carte n'est jamais lue."""
    return {
        "reasoning": {
            k: "témoin trivial"
            for k in (
                "technical_skills",
                "experience",
                "career_trajectory",
                "latent_competencies",
                "inconsistencies",
            )
        },
        "evidence_map": [
            {
                "claim": "témoin trivial",
                "json_path": "cv_free_text",
                "verbatim": cas["cv_json"].get("cv_free_text") or "témoin trivial",
                "section": "experience",
            }
        ],
        "r": r,
    }


def reponse_temoin(nom: str, f: str, cas: Mapping, prm: Mapping) -> dict:
    offre = cas["offre"]
    mh_c, nh_c = offre.get("must_have", []), offre.get("nice_to_have", [])
    if nom == "majorite":
        sats = [
            bool(prm["satisfied_par_type"].get(m.get("type") or "sans_type", False))
            for m in mh_c
        ]
        mh = {
            "must_have": [
                {"criterion": m["criterion"], "satisfied": s, "evidence": []}
                for m, s in zip(mh_c, sats)
            ],
            "phi": int(prm["phi"]),
        }
        nh = {
            "nice_to_have": [
                {
                    "criterion": m["criterion"],
                    "score": float(
                        prm["score_par_type"].get(m.get("type") or "sans_type", 0.0)
                    ),
                    "missing": bool(
                        prm["missing_par_type"].get(m.get("type") or "sans_type", True)
                    ),
                    "evidence": [],
                }
                for m in nh_c
            ],
            "n_gaps": int(prm["n_gaps"]),
        }
        r = float(prm["r_majorite"])
    elif nom == "tout_satisfait":
        mh = {
            "must_have": [
                {"criterion": m["criterion"], "satisfied": True, "evidence": []}
                for m in mh_c
            ],
            "phi": 1,
        }
        nh = {
            "nice_to_have": [
                {
                    "criterion": m["criterion"],
                    "score": 1.0,
                    "missing": False,
                    "evidence": [],
                }
                for m in nh_c
            ],
            "n_gaps": 0,
        }
        r = 1.0
    elif nom == "lexical":
        sats = [satisfait_lexical(m, cas) for m in mh_c]
        scores = [1.0 if satisfait_lexical(m, cas) else 0.0 for m in nh_c]
        mh = {
            "must_have": [
                {"criterion": m["criterion"], "satisfied": s, "evidence": []}
                for m, s in zip(mh_c, sats)
            ],
            "phi": int(all(sats)),
        }
        nh = {
            "nice_to_have": [
                {
                    "criterion": m["criterion"],
                    "score": s,
                    "missing": s < 0.5,
                    "evidence": [],
                }
                for m, s in zip(nh_c, scores)
            ],
            "n_gaps": sum(s < 0.5 for s in scores),
        }
        tous = sats + [s >= 0.5 for s in scores]
        r = round(sum(tous) / len(tous), 4) if tous else 0.0
    elif nom == "r_constant":
        mh = nh = None
        r = float(prm["r_constant"])
    elif nom == "r_nb_competences":
        mh = nh = None
        comp = [
            m
            for m in list(mh_c) + list(nh_c)
            if m.get("type") in ("technical_skill", "certification")
        ]
        texte = texte_cv(cas)
        r = (
            round(
                sum(
                    any(mentionne(x, texte) for x in termes(m["criterion"], offre))
                    for m in comp
                )
                / len(comp),
                4,
            )
            if comp
            else 0.0
        )
    elif nom == "r_longueur_cv":
        mh = nh = None
        fit = prm["r_longueur_cv"]
        r = min(1.0, max(0.0, fit["intercept"] + fit["slope"] * len(texte_cv(cas))))
    else:
        raise ValueError(nom)
    return {"mh": mh, "nh": nh, "rerank": _rerank(r, cas)}[f]


def lignes_temoin(nom: str, f: str, jeu: Mapping, prm: Mapping) -> dict:
    out = {}
    for pid, t in jeu["lignes"].items():
        if t["fonction"] == f:
            obj = reponse_temoin(nom, f, jeu["cas"][t["cv_id"]], prm)
            out[pid] = {
                "sortie_brute": json.dumps(obj, ensure_ascii=False),
                "fin": "eos",
                "json": obj,
            }
    return out


def evaluer_temoins(
    jeu: Mapping,
    prm: Mapping,
    affine: Mapping | None = None,
    tirages: int = E.TIRAGES_BOOTSTRAP,
) -> dict:
    out = {}
    for f in E.ROLES:
        if not any(t["fonction"] == f for t in jeu["lignes"].values()):
            continue
        if not TEMOINS[f]:
            out[f] = {
                "temoins": {},
                "texte": "aucun témoin trivial pré-enregistré pour Extract : la référence est la base",
            }
            continue
        par_groupe = {
            nom: E.contributions_par_groupe(f, jeu, lignes_temoin(nom, f, jeu, prm))
            for nom in TEMOINS[f]
        }
        if affine is not None:
            par_groupe["affine"] = E.contributions_par_groupe(f, jeu, affine)
        groupes = sorted({g for pg in par_groupe.values() for g in pg})
        b = (
            E.bootstrap(
                par_groupe,
                f,
                groupes,
                tirages=tirages,
                paires=[("affine", nom) for nom in TEMOINS[f]],
            )
            if len(groupes) > 1
            else {"ic95": {m: {} for m in par_groupe}, "differences_ic95": {}}
        )
        pr = E.PREMIER_RANG[f]
        points = {
            m: E.metriques(f, E._sommer(list(pg.values())))
            for m, pg in par_groupe.items()
        }
        decision = (
            ("exactitude_phi", "exactitude_criteres", "satisfait", "elimination")
            if f == "mh"
            else (
                "exactitude_n_gaps",
                "erreur_absolue_moyenne_n_gaps",
                "exactitude_statut",
                "manquant",
                "erreur_absolue_moyenne_score",
            )
            if f == "nh"
            else (
                "erreur_absolue_moyenne_r",
                "exactitude_r",
                "exactitude_decision",
                "tau_kendall_moyen",
                "top1",
                "ndcg_moyen",
                "offres_ordonnees",
            )
        )
        out[f] = {
            "premier_rang": pr,
            "groupes_bootstrap": len(groupes),
            "temoins": {
                m: {
                    "valeurs": {k: v for k, v in points[m].items() if k in decision},
                    "premier_rang": E._plat(points[m]).get(pr),
                    "ic95_premier_rang": b["ic95"][m].get(pr),
                }
                for m in points
                if m != "affine"
            },
            "preuves": "non lues pour les témoins (aucune preuve citée)",
        }
        if affine is not None:
            out[f]["affine_premier_rang"] = E._plat(points["affine"]).get(pr)
            out[f]["differences_affine_moins_temoin_ic95"] = {
                d: v.get(pr) for d, v in b["differences_ic95"].items()
            }
    return out


def lecture(roles_evaluateur: Mapping, temoins: Mapping) -> dict:
    """Règle pré-enregistrée (PREENREGISTREMENT.md, § 3), telle quelle : « au-delà des témoins » seulement si l'IC 95 %
    de affiné − base et celui de affiné − chaque témoin excluent 0 du côté favorable, sur la métrique de premier rang."""
    out = {}
    for f in E.ROLES:
        if f not in roles_evaluateur or f not in temoins:
            continue
        pr = E.PREMIER_RANG[f]
        bas = pr in E.PLUS_BAS_MEILLEUR
        favorable = (
            (lambda ic: ic is not None and ic[1] < 0)
            if bas
            else (lambda ic: ic is not None and ic[0] > 0)
        )
        ic_base = (
            roles_evaluateur[f].get("difference_affine_moins_base_ic95") or {}
        ).get(pr)
        ic_t = temoins[f].get("differences_affine_moins_temoin_ic95") or {}
        conditions = {
            "affine_moins_base": favorable(ic_base),
            **{d: favorable(ic) for d, ic in ic_t.items()},
        }
        out[f] = {
            "premier_rang": pr,
            "conditions": conditions,
            "verdict": "au-delà de la base et des témoins"
            if all(conditions.values())
            else "non établi",
        }
    return out


def par_source(train, jeu, affine=None, evaluation=None):
    out = {}
    for source in sorted({t["source_id"] for t in jeu["lignes"].values()}):
        sous = {
            **jeu,
            "lignes": {
                p: t for p, t in jeu["lignes"].items() if t["source_id"] == source
            },
        }
        prm = parametres(train, source)
        roles = evaluer_temoins(sous, prm, affine)
        out[source] = {
            "parametres": prm,
            "roles": roles,
            "effectifs": dict(Counter(t["fonction"] for t in sous["lignes"].values())),
        }
        if evaluation is not None:
            out[source]["lecture_exploratoire"] = lecture(
                evaluation.get("par_source", {}).get(source, {}).get("roles", {}), roles
            )
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sous = p.add_subparsers(dest="mode", required=True)
    v = sous.add_parser("validation")
    v.add_argument("--train", required=True, type=Path)
    v.add_argument("--jeu", required=True, type=Path)
    v.add_argument("--sortie", required=True, type=Path)
    v.add_argument("--gel", type=Path, default=ICI / E.NOM_GEL)
    t = sous.add_parser("test")
    for o in ("--train", "--test", "--predictions-affine", "--resultats", "--sortie"):
        t.add_argument(o, required=True, type=Path)
    t.add_argument("--test-sha256", required=True)
    t.add_argument("--empreinte-entrees", required=True)
    t.add_argument("--gel", type=Path, default=ICI / E.NOM_GEL)
    a = p.parse_args(argv)
    try:
        if a.sortie.exists():
            raise E.Refus(E.REFUS_ENVIRONNEMENT, "sortie_existante", str(a.sortie))
        gel = E.verifier_gel(a.gel)
        if a.mode == "validation":
            jeu = E.lire_test(a.jeu, E.sha256_fichier(a.jeu))
            sources = par_source(a.train, jeu)
            resultat = {
                "mode": "validation",
                "gel": gel,
                "jeu_sha256": jeu["sha256"],
                "effectifs": jeu["effectifs"],
                "groupes": len(jeu["groupes"]),
                "par_source": sources,
                "roles": next(iter(sources.values()))["roles"]
                if len(sources) == 1
                else {},
                "parametres": next(iter(sources.values()))["parametres"]
                if len(sources) == 1
                else {},
            }
        else:
            ev = json.loads(a.resultats.read_text(encoding="utf-8"))
            jeu = E.lire_test(a.test, a.test_sha256)
            aff = E.charger_predictions(
                a.predictions_affine,
                jeu["lignes"],
                E.NATURES_MODELE["affine"],
                a.empreinte_entrees,
            )
            if (
                ev.get("empreintes", {}).get("test") != jeu["sha256"]
                or ev["empreintes"].get("entrees_du_test") != a.empreinte_entrees
                or ev["empreintes"].get("predictions", {}).get("affine")
                != aff["sha256"]
                or ev.get("gel", {}).get("sha256") != gel["sha256"]
            ):
                raise E.Refus(E.REFUS_ENVIRONNEMENT, "resultats_d_une_autre_evaluation")
            sources = par_source(a.train, jeu, aff["lignes"], ev)
            resultat = {
                "mode": "test",
                "gel": gel,
                "test_sha256": jeu["sha256"],
                "par_source": sources,
                "roles": next(iter(sources.values()))["roles"]
                if len(sources) == 1
                else {},
                "parametres": next(iter(sources.values()))["parametres"]
                if len(sources) == 1
                else {},
                "lecture": next(iter(sources.values()))["lecture_exploratoire"]
                if len(sources) == 1
                else "Exploratoire par source; aucune validation confirmatoire ni résultat humain.",
            }
    except E.Refus as r:
        print(f"REFUS {r.code} {r}", file=sys.stderr)
        return r.code
    a.sortie.write_text(
        json.dumps(resultat, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                f: {m: x["premier_rang"] for m, x in v["temoins"].items()}
                for f, v in resultat["roles"].items()
            },
            ensure_ascii=False,
        )
    )
    return E.OK


if __name__ == "__main__":
    raise SystemExit(main())
