"""Shared helpers of paires/: read-only import of ../lanceur/protocole.py, strict JSON, JSON paths,
the JSON-schema subset used by the specification, NFKC, the evidence check of the manuscript
(section 4.3, p. 13 of the PDF), provenance of a supervised response.

Nothing here generates a response, reads a real CV or writes a file.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import re
import sys
import unicodedata
from pathlib import Path
from typing import Any, Iterable, Mapping

ICI = Path(__file__).resolve().parent
ETUDE = ICI.parent
PROTOCOLE_PY = ETUDE / "lanceur" / "protocole.py"
SPECIFICATION = ICI / "specification_fonctions.json"


def _charger_protocole():
    """Import ../lanceur/protocole.py read-only (no bytecode under -B), under a private name."""
    nom = "protocole_paires_lecture_seule"
    if nom in sys.modules:
        return sys.modules[nom]
    spec = importlib.util.spec_from_file_location(nom, PROTOCOLE_PY)
    module = importlib.util.module_from_spec(spec)
    sys.modules[nom] = module
    spec.loader.exec_module(module)
    for attendu in ("verifier_contrat", "controler_structure", "sceller", "lire_jsonl", "CONTRAT_VERSION",
                    "CLES_EMPREINTE", "BALISE", "Refus", "RS"):
        if not hasattr(module, attendu):
            raise ImportError(f"lanceur/protocole.py ne fournit plus {attendu}")
    return module


P = _charger_protocole()
PROTOCOLE_SHA256 = hashlib.sha256(PROTOCOLE_PY.read_bytes()).hexdigest()
RS = Path(P.RS)
ROOT = RS.parent

FONCTIONS = ("extract", "mh", "nh", "rerank", "verify")
AVEC_OFFRE = {"extract": False, "mh": True, "nh": True, "rerank": True, "verify": False}
PROVENANCES = ("annotation_humaine", "modele_enseignant", "autre", "jeu_synthetique_regles")
# Closed list of admitted provenance types, per mode (review of round 3, point B2). The real mode
# stays closed: its list is empty until BRAIN decides which types it admits.
POLITIQUE_PROVENANCE = {"fictif": ("annotation_humaine", "modele_enseignant", "autre"),
                        "synthetique": ("jeu_synthetique_regles",),
                        "reel": ()}
# Synthetic sources and the only declaration admitted for each: rule supervision, never human.
SOURCE_CMS = "michaelozon/candidate-matching-synthetic"
SOURCE_MINI_FICTIF = "fictif/mini-jeu-cms"
SOURCES_SYNTHETIQUES = {
    SOURCE_CMS: {"nature": "entièrement synthétique (Qwen2.5)", "supervision": "règles du jeu, non humaine",
                 "licence": "MIT", "fictif": False},
    SOURCE_MINI_FICTIF: {"nature": "entièrement synthétique (FICTIF, imitation de la structure déclarée du jeu)",
                         "supervision": "règles du mini-jeu, non humaine", "licence": "MIT", "fictif": True},
}
JEUX = ("train", "validation", "test")
# Full sentence, not a word: « contrats FICTIFS » no longer counts (review of round 3, point N2).
MARQUE_FICTIF = "DONNÉES FICTIVES : aucune personne réelle."
PLACE_CV, PLACE_OFFRE = "{{CV_DATA}}", "{{JOB_OFFER}}"
REFUS_DONNEES, REFUS_SPEC = 3, 5
VERBATIM_MIN, VERBATIM_MAX = 8, 240


class RefusPaires(Exception):
    def __init__(self, code: int, motif: str, details: Any = None):
        texte = json.dumps(details, ensure_ascii=False, default=str)[:1500] if details is not None else ""
        super().__init__(f"{motif} {texte}".strip())
        self.code, self.motif, self.details = code, motif, details


def sha256_octets(octets: bytes) -> str:
    return hashlib.sha256(octets).hexdigest()


def sha256_fichier(chemin: Path) -> str:
    return sha256_octets(Path(chemin).read_bytes())


def chemin_source(c: str) -> Path:
    for prefixe, base in (("ROOT:", ROOT), ("RS:", RS), ("ETUDE:", ETUDE)):
        if c.startswith(prefixe):
            return base / c[len(prefixe):]
    return Path(c)


# --- Strict JSON -------------------------------------------------------------------------------

def _sans_doublon(paires: list[tuple[str, Any]]) -> dict:
    d: dict = {}
    for k, v in paires:
        if k in d:
            raise ValueError(f"clé en double : {k}")
        d[k] = v
    return d


def _constante_interdite(nom: str) -> Any:
    raise ValueError(f"constante hors norme JSON : {nom}")


def lire_json_strict(texte: str) -> Any:
    """One JSON document: no duplicate key, no NaN or Infinity."""
    return json.loads(texte, object_pairs_hook=_sans_doublon, parse_constant=_constante_interdite)


def lire_jsonl_strict(chemin: Path) -> tuple[list[dict], str]:
    """Every non-empty line is one JSON object; the hashed bytes are the parsed bytes."""
    octets = Path(chemin).read_bytes()
    lignes = []
    for i, ligne in enumerate(octets.decode("utf-8").splitlines(), start=1):
        if not ligne.strip():
            continue
        try:
            objet = lire_json_strict(ligne)
        except ValueError as e:
            raise RefusPaires(REFUS_DONNEES, "ligne_json_illisible", {"fichier": Path(chemin).name, "ligne": i, "erreur": str(e)}) from None
        if not isinstance(objet, dict):
            raise RefusPaires(REFUS_DONNEES, "ligne_json_non_objet", {"fichier": Path(chemin).name, "ligne": i})
        lignes.append(objet)
    return lignes, sha256_octets(octets)


# --- JSON paths: 'experiences[2].missions[0]' -------------------------------------------------

_SEGMENT = re.compile(r"(?:^|\.)([^.\[\]]+)|\[(\d+|\*)\]")


def segments(chemin: Any) -> list | None:
    if not isinstance(chemin, str) or not chemin or chemin.startswith("."):
        return None
    out, fin = [], 0
    for m in _SEGMENT.finditer(chemin):
        if m.start() != fin:
            return None
        fin = m.end()
        if m.group(1) is not None:
            out.append(m.group(1))
        else:
            out.append("*" if m.group(2) == "*" else int(m.group(2)))
    return out if fin == len(chemin) else None


def valeurs_au_chemin(objet: Any, chemin: str) -> list:
    segs = segments(chemin)
    if segs is None:
        return []
    courants = [objet]
    for s in segs:
        suivants = []
        for o in courants:
            if s == "*":
                suivants += list(o.values()) if isinstance(o, dict) else (list(o) if isinstance(o, list) else [])
            elif isinstance(s, int):
                if isinstance(o, list) and 0 <= s < len(o):
                    suivants.append(o[s])
            elif isinstance(o, dict) and s in o:
                suivants.append(o[s])
        courants = suivants
    return courants


def chemin_existe(objet: Any, chemin: Any) -> bool:
    """An exact path (no wildcard) that leads to a value."""
    segs = segments(chemin)
    return bool(segs) and "*" not in segs and len(valeurs_au_chemin(objet, chemin)) == 1


def feuilles(valeur: Any) -> list[str]:
    """Scalar leaves of a JSON value, as text, in document order."""
    if isinstance(valeur, dict):
        return [x for v in valeur.values() for x in feuilles(v)]
    if isinstance(valeur, list):
        return [x for v in valeur for x in feuilles(v)]
    if valeur is None:
        return []
    if isinstance(valeur, bool):
        return ["true" if valeur else "false"]
    return [str(valeur)]


def nfkc(texte: str) -> str:
    return unicodedata.normalize("NFKC", texte)


# --- JSON-schema subset ----------------------------------------------------------------------

MOTS_SCHEMA = {"type", "required", "properties", "additionalProperties", "items", "enum", "minimum", "maximum",
               "minLength", "minItems", "pattern"}
ANNOTATIONS_SCHEMA = {"title", "description"}
TYPES_SCHEMA = ("object", "array", "string", "integer", "number", "boolean", "null")


def verifier_schema(schema: Any, ou: str = "$") -> None:
    """Only the supported keywords; anything else would be silently ignored, so it is refused."""
    if not isinstance(schema, Mapping):
        raise RefusPaires(REFUS_SPEC, "schema_non_objet", ou)
    inconnus = set(schema) - MOTS_SCHEMA - ANNOTATIONS_SCHEMA
    if inconnus:
        raise RefusPaires(REFUS_SPEC, "mot_de_schema_non_pris_en_charge", {"ou": ou, "mots": sorted(inconnus)})
    types = schema.get("type")
    for t in (types if isinstance(types, list) else [types] if types is not None else []):
        if t not in TYPES_SCHEMA:
            raise RefusPaires(REFUS_SPEC, "type_de_schema_inconnu", {"ou": ou, "type": t})
    if "pattern" in schema:
        re.compile(schema["pattern"])
    for k, sous in (schema.get("properties") or {}).items():
        verifier_schema(sous, f"{ou}.{k}")
    if isinstance(schema.get("items"), Mapping):
        verifier_schema(schema["items"], f"{ou}[]")
    if isinstance(schema.get("additionalProperties"), Mapping):
        verifier_schema(schema["additionalProperties"], f"{ou}.*")


def _du_type(v: Any, t: str) -> bool:
    if t == "object":
        return isinstance(v, dict)
    if t == "array":
        return isinstance(v, list)
    if t == "string":
        return isinstance(v, str)
    if t == "integer":
        return isinstance(v, int) and not isinstance(v, bool)
    if t == "number":
        return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
    if t == "boolean":
        return isinstance(v, bool)
    return v is None


def erreurs_schema(v: Any, schema: Mapping[str, Any], ou: str = "$") -> list[str]:
    """Every violation of the schema subset, with its path."""
    if "type" in schema:
        types = schema["type"] if isinstance(schema["type"], list) else [schema["type"]]
        if not any(_du_type(v, t) for t in types):
            return [f"{ou} : type {type(v).__name__} au lieu de {types}"]
    err = []
    if "enum" in schema and v not in schema["enum"]:
        err.append(f"{ou} : {v!r} hors de {schema['enum']}")
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        if "minimum" in schema and v < schema["minimum"]:
            err.append(f"{ou} : {v} < {schema['minimum']}")
        if "maximum" in schema and v > schema["maximum"]:
            err.append(f"{ou} : {v} > {schema['maximum']}")
    if isinstance(v, str):
        if "minLength" in schema and len(v.strip()) < schema["minLength"]:
            err.append(f"{ou} : texte de moins de {schema['minLength']} caractères")
        if "pattern" in schema and not re.search(schema["pattern"], v):
            err.append(f"{ou} : {v!r} ne suit pas le motif {schema['pattern']}")
    if isinstance(v, dict):
        for k in schema.get("required", []):
            if k not in v:
                err.append(f"{ou} : clé obligatoire absente {k}")
        props = schema.get("properties") or {}
        for k, x in v.items():
            if k in props:
                err += erreurs_schema(x, props[k], f"{ou}.{k}")
            elif schema.get("additionalProperties") is False:
                err.append(f"{ou} : clé non prévue {k}")
            elif isinstance(schema.get("additionalProperties"), Mapping):
                err += erreurs_schema(x, schema["additionalProperties"], f"{ou}.{k}")
    if isinstance(v, list):
        if "minItems" in schema and len(v) < schema["minItems"]:
            err.append(f"{ou} : moins de {schema['minItems']} éléments")
        if isinstance(schema.get("items"), Mapping):
            for i, x in enumerate(v):
                err += erreurs_schema(x, schema["items"], f"{ou}[{i}]")
    return err


def proprietes(schema: Mapping[str, Any], prefixe: str = "") -> list[str]:
    """Every property path the schema defines ('experiences[].missions'), for coverage checks."""
    out = []
    for k, sous in (schema.get("properties") or {}).items():
        chemin = f"{prefixe}.{k}" if prefixe else k
        out.append(chemin)
        out += proprietes(sous, chemin)
        if isinstance(sous.get("items"), Mapping):
            out += proprietes(sous["items"], f"{chemin}[]")
    return out


def serialiser(valeur: Any, schema: Mapping[str, Any] | None) -> str:
    """The supervised answer as the model must write it: keys in the order of the specification
    (reasoning before score and evidence), UTF-8, one line, no key sorting."""
    def ordonner(v: Any, s: Mapping[str, Any] | None) -> Any:
        if isinstance(v, dict):
            props = list(((s or {}).get("properties") or {}).keys())
            cles = [k for k in props if k in v] + sorted(k for k in v if k not in props)
            return {k: ordonner(v[k], ((s or {}).get("properties") or {}).get(k)) for k in cles}
        if isinstance(v, list):
            return [ordonner(x, (s or {}).get("items") if isinstance((s or {}).get("items"), Mapping) else None) for x in v]
        return v
    return json.dumps(ordonner(valeur, schema), ensure_ascii=False, allow_nan=False)


def json_canonique(valeur: Any) -> str:
    """Data blocks (CV JSON, offer JSON): sorted keys, one line, UTF-8."""
    return json.dumps(valeur, ensure_ascii=False, sort_keys=True, allow_nan=False)


# --- Evidence check of section 4.3 (p. 13 of the PDF) ----------------------------------------

def verification_43(entree: Mapping[str, Any], cv_json: Any, texte_source: str) -> dict:
    """Deterministic check of one Evidence Map entry: the json_path exists in the CV JSON, the
    verbatim is 8 to 240 characters long and present in the source text after NFKC. Returns the
    tuple {ok, offset, reason} of p. 13; the offset is counted in the NFKC-normalised source."""
    if not chemin_existe(cv_json, entree.get("json_path")):
        return {"ok": False, "offset": None, "reason": "json_path_absent"}
    v = entree.get("verbatim")
    if not isinstance(v, str) or not v.strip():
        return {"ok": False, "offset": None, "reason": "verbatim_absent"}
    if not VERBATIM_MIN <= len(nfkc(v)) <= VERBATIM_MAX:
        return {"ok": False, "offset": None, "reason": "longueur_hors_bornes"}
    position = nfkc(texte_source).find(nfkc(v))
    if position < 0:
        return {"ok": False, "offset": None, "reason": "verbatim_absent_du_texte"}
    return {"ok": True, "offset": position, "reason": None}


def ancrage_au_chemin(entree: Mapping[str, Any], cv_json: Any) -> dict:
    """For answers whose input is the CV JSON only (MH, NH, Rerank): the same check, with the text
    of the value at json_path as source (p. 12: the re-ranker receives only the certified JSON)."""
    valeurs = valeurs_au_chemin(cv_json, entree.get("json_path")) if chemin_existe(cv_json, entree.get("json_path")) else []
    source = "\n".join(feuilles(valeurs[0])) if valeurs else ""
    return verification_43(entree, cv_json, source)


# --- Provenance of a supervised answer --------------------------------------------------------

def erreurs_provenance(prov: Any, mode: str = "fictif", source: str | None = None, revision: str | None = None) -> list[str]:
    """A supervised answer is used only with a declared provenance: who or what produced it, of a
    type admitted for the mode. A provenance that names a synthetic source must be the declaration
    admitted for that source, whatever the mode: rule supervision, never a human annotation."""
    if not isinstance(prov, Mapping):
        return ["provenance absente"]
    err = []
    admis = POLITIQUE_PROVENANCE.get(mode, ())
    if prov.get("type") not in PROVENANCES:
        err.append(f"type de provenance {prov.get('type')!r} hors de {list(PROVENANCES)}")
    elif prov.get("type") not in admis:
        err.append(f"type de provenance {prov.get('type')!r} non admis en mode {mode} (admis : {list(admis)})")
    nommee = prov.get("source")
    if nommee in SOURCES_SYNTHETIQUES or prov.get("type") == "jeu_synthetique_regles":
        attendu = SOURCES_SYNTHETIQUES.get(nommee)
        if attendu is None:
            err.append(f"source synthétique inconnue {nommee!r}")
        else:
            if prov.get("type") != "jeu_synthetique_regles":
                err.append(f"la source {nommee} n'admet que la déclaration jeu_synthetique_regles, pas {prov.get('type')!r}")
            for cle in ("nature", "supervision", "licence"):
                if prov.get(cle) != attendu[cle]:
                    err.append(f"provenance de {nommee} : {cle} {prov.get(cle)!r} au lieu de {attendu[cle]!r}")
            if not isinstance(prov.get("revision"), str) or not re.fullmatch(r"[0-9a-f]{40}", prov["revision"]):
                err.append(f"provenance de {nommee} : révision du dépôt absente (40 caractères hexadécimaux)")
    if source is not None and nommee != source:
        err.append(f"provenance d'une autre source ({nommee!r}) que celle de l'adaptation ({source!r})")
    if revision is not None and prov.get("revision") != revision:
        err.append(f"provenance d'une autre révision ({prov.get('revision')!r}) que celle de l'adaptation")
    if not isinstance(prov.get("detail"), str) or len(prov["detail"].strip()) < 10:
        err.append("détail de provenance absent ou trop court (10 caractères au moins)")
    if not isinstance(prov.get("date"), str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", prov["date"]):
        err.append("date de provenance absente (AAAA-MM-JJ)")
    exigences = {"annotation_humaine": ("annotateurs", "consigne"), "modele_enseignant": ("modele", "revision", "execution"),
                 "autre": ("methode",), "jeu_synthetique_regles": ("source", "revision", "licence", "nature", "supervision")}
    for cle in exigences.get(prov.get("type"), ()):
        v = prov.get(cle)
        if v in (None, "", []) or (isinstance(v, str) and not v.strip()):
            err.append(f"provenance {prov.get('type')} sans « {cle} »")
    if prov.get("type") == "modele_enseignant" and prov.get("execution") not in (None, "locale", "api_externe"):
        err.append("exécution du modèle enseignant : « locale » ou « api_externe »")
    if prov.get("type") == "annotation_humaine" and not (isinstance(prov.get("annotateurs"), list)
                                                         and all(isinstance(a, str) and a.strip() for a in prov["annotateurs"])):
        err.append("annotateurs : liste d'identifiants pseudonymes attendue")
    return err


def marque_fictive(*textes: Any) -> bool:
    return all(isinstance(t, str) and MARQUE_FICTIF in t for t in textes)


def charger_specification(chemin: Path = SPECIFICATION) -> tuple[dict, str]:
    octets = Path(chemin).read_bytes()
    spec = lire_json_strict(octets.decode("utf-8"))
    for f in FONCTIONS:
        if f not in spec.get("fonctions", {}):
            raise RefusPaires(REFUS_SPEC, "fonction_absente_de_la_specification", f)
        verifier_schema(spec["fonctions"][f]["reponse"]["schema"], f"{f}.reponse")
    for nom, e in spec.get("entrees", {}).items():
        verifier_schema(e["schema"], f"entrees.{nom}")
    return spec, sha256_octets(octets)

