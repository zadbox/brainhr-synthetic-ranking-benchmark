"""Content separation of offers and prompt templates between splits (fourth round).

brainhr_plus/splits.py checks the identifiers (candidate_id, offer_id, mission_id, template_id) and
the textual proximity of cv_text only; protocole.sceller adds the inclusion of CV and offer texts in
what another split shows. Neither proves that two offers, or two templates, of different splits do
not say the same thing under two identifiers. These checks work on content:

  - offers: one text per offer_id; between splits, no identical text, no near duplicate (Jaccard of
    the 5-word fragments of protocole.fragments at or above 0.8), no inclusion (at least half of an
    offer's fragments inside another split's offer);
  - templates: the template is rebuilt from each row (system message, and user message with its
    data blocks put back as {{CV_DATA}} and {{JOB_OFFER}}); one content per template_id; between
    splits, no two templates of the same family (same text once case, digits and split names such as
    train, val, validation, test are neutralised) and no near duplicate. Renaming one template with
    a split suffix therefore proves nothing and is refused.

brainhr_plus is only imported, read-only, through protocole.py. Nothing here writes a file.
"""
from __future__ import annotations

import importlib.util
import re
import sys
import unicodedata
from collections import defaultdict
from itertools import combinations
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
SEUIL_QUASI = P.SEUIL_QUASI_DOUBLON
SEUIL_INCLUSION = P.SEUIL_INCLUSION
_NOMS_DE_JEUX = re.compile(r"\b(?:train(?:ing)?|entra[iî]nement|valid(?:ation)?|val|dev|test|essai|holdout|split|jeu)\b")


def squelette_gabarit(ligne: Mapping[str, Any]) -> str:
    """The prompt template of a row: system message, and user message with its blocks replaced by marks."""
    msgs = ligne["messages"]
    systeme = msgs[0]["content"] if msgs[0]["role"] == "system" else ""
    utilisateur = msgs[-2]["content"].replace(f"{P.CV_OUVRE}{ligne['cv_text']}{P.CV_FERME}", K.PLACE_CV)
    if ligne.get("offer_text") is not None:
        utilisateur = utilisateur.replace(f"{P.OFFRE_OUVRE}{ligne['offer_text']}{P.OFFRE_FERME}", K.PLACE_OFFRE)
    return systeme + "\n" + utilisateur


def famille(texte: str) -> str:
    """Family form of a template: NFKC, case folded, digits and split names neutralised, spaces collapsed."""
    t = unicodedata.normalize("NFKC", texte).casefold()
    t = re.sub(r"[_\-]+", " ", t)
    t = _NOMS_DE_JEUX.sub(" <jeu> ", t)
    t = re.sub(r"\d+", " <n> ", t)
    return " ".join(t.split())


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a or b else 0.0


def controler(splits: Mapping[str, Sequence[Mapping[str, Any]]]) -> tuple[list[str], dict]:
    """Refusals and counts for offers and templates across splits."""
    refus: list[str] = []
    offres: dict[str, dict[str, str]] = {j: {} for j in splits}
    gabarits: dict[str, dict[str, str]] = {j: {} for j in splits}
    for j, lignes in splits.items():
        for l in lignes:
            if l.get("offer_text") is not None:
                avant = offres[j].setdefault(l["offer_id"], l["offer_text"])
                if avant != l["offer_text"]:
                    refus.append(f"offre {l['offer_id']} : deux textes différents sous le même identifiant")
            s = squelette_gabarit(l)
            avant = gabarits[j].setdefault(l["template_id"], s)
            if avant != s:
                refus.append(f"gabarit {l['template_id']} : deux contenus différents sous le même identifiant")
    mesures = {"offres": {j: len(v) for j, v in offres.items()}, "gabarits": {j: len(v) for j, v in gabarits.items()},
               "offres_identiques": 0, "offres_quasi_identiques": 0, "offres_incluses": 0,
               "gabarits_meme_famille": 0, "gabarits_quasi_identiques": 0}
    frag_o = {j: {i: P.fragments(t) for i, t in v.items()} for j, v in offres.items()}
    for ja, jb in combinations(splits, 2):
        for ia, ta in offres[ja].items():
            for ib, tb in offres[jb].items():
                if K.nfkc(ta).strip() == K.nfkc(tb).strip():
                    mesures["offres_identiques"] += 1
                    refus.append(f"offres {ia} ({ja}) et {ib} ({jb}) : même texte")
                elif jaccard(frag_o[ja][ia], frag_o[jb][ib]) >= SEUIL_QUASI:
                    mesures["offres_quasi_identiques"] += 1
                    refus.append(f"offres {ia} ({ja}) et {ib} ({jb}) : quasi identiques")
        cote_a = [((ja, i), f) for i, f in frag_o[ja].items()]
        cote_b = [((jb, i), f) for i, f in frag_o[jb].items()]
        for x in P.inclusions(cote_a, cote_b) + P.inclusions(cote_b, cote_a):
            mesures["offres_incluses"] += 1
            refus.append(f"offre {x['document'][1]} ({x['document'][0]}) incluse à {x['part']:.0%} dans l'offre {x['texte'][1]} ({x['texte'][0]})")
        for ia, sa in gabarits[ja].items():
            for ib, sb in gabarits[jb].items():
                if famille(sa) == famille(sb):
                    mesures["gabarits_meme_famille"] += 1
                    refus.append(f"gabarits {ia} ({ja}) et {ib} ({jb}) : même famille, seul le nom du jeu ou un nombre change")
                elif jaccard(P.fragments(famille(sa)), P.fragments(famille(sb))) >= SEUIL_QUASI:
                    mesures["gabarits_quasi_identiques"] += 1
                    refus.append(f"gabarits {ia} ({ja}) et {ib} ({jb}) : quasi identiques")
    return refus, mesures
