"""Pure logic of the QLoRA NF4 launcher: no torch, peft or bitsandbytes import here.

Everything that decides whether a run may start is in this module, so it can be tested
without a GPU: protocol values and their provenance (../matrice_nf4.json), sealing of the
splits by the data custodian, binding of the bytes actually loaded to that sealing and to
the separation audit, chat template, labels, length policy, padding, dependency lock,
learning-rate schedule and stop reasons.

Binding rule (the gap found in scripts/train_qlora.py, which only read audit["clean"]):
the launcher reads each train/validation file once, hashes those exact bytes, parses the
rows from the same bytes, then requires that
  - the file hashes equal the custodian's sealing record, made with the same audit code;
  - the audit report and the test fingerprints are the very files named by that record;
  - the order-independent row hashes it recomputes equal the audit's manifest hashes;
  - every row follows the row contract below, so the audited fields are the text the
    model actually receives;
  - its own re-run of both audits (identifiers and cv_text; effective content) on the
    loaded train/validation rows is clean;
  - no identifier, user message or conversation of the loaded rows appears in the test
    fingerprints, which cover every test row.
The launcher never reads test content; near-duplicate content against the test set rests
on the custodian's audit, bound to the test rows by their manifest hash. Hashes prove
consistency with a sealing record that is trusted; they do not authenticate its author.

Row contract (version CONTRAT_VERSION): non-empty unique pair_id across the three splits;
messages [system?, user, assistant]. Delimiter tags are parsed, case-insensitively and with
any spacing or attribute: the user message holds exactly one <CV_DATA>…</CV_DATA> block whose
content equals cv_text, and one <JOB_OFFER>…</JOB_OFFER> block equal to offer_text when the
row declares one, none otherwise, in either order, spelled exactly so. Any other tag
(extra, nested, unclosed, variant spelling) in any message, or a tag inside cv_text or
offer_text, is refused: there is no escaping, such data must be cleaned upstream.

Two content audits, both over every pair of splits:
  - near duplicates of the effective content (user + assistant; the system message is left
    out of this one because it is shared by design);
  - inclusion: every cv_text and offer_text of one split is searched in everything the
    model is shown for each row of the other split (system + user + assistant): a document
    is included when at least SEUIL_INCLUSION of its 5-word fragments appear in one row.
The test fingerprints carry the 64-bit hashes of the fragments of each test document, so the
launcher repeats the inclusion check against the test without its text. Hashed fragments
still expose some information to a party able to guess candidate phrases.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
import statistics
import sys
import time
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, Mapping

ICI = Path(__file__).resolve().parent
ETUDE = ICI.parent
RS = ETUDE.parents[1]
sys.path.insert(0, str(RS))

from brainhr_plus.splits import GROUP_KEYS, _shingles, audit_splits, find_near_duplicates, manifest_hash  # noqa: E402

MATRICE = ETUDE / "matrice_nf4.json"
PREUVE_BASE = ETUDE / "preuves/hf_api_2026-11-06/meta_llama3_8b_instruct.json"
OUTILS = {"lanceur/protocole.py": Path(__file__).resolve(),
          "brainhr_plus/splits.py": RS / "brainhr_plus/splits.py",
          "brainhr_plus/normalize.py": RS / "brainhr_plus/normalize.py"}
BASE = "meta-llama/Meta-Llama-3-8B-Instruct"
REVISION = "8afb486c1db24fe5011ec46dfbe5b5dccdb575c2"
GABARIT_SHA256 = "ba03a121d097859c7b5b9cd03af99aafe95275210d2876f642ad9929a150f122"
PROJECTIONS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
EOT = "<|eot_id|>"
IGNORE = -100
CLES_EMPREINTE = ("pair_id",) + GROUP_KEYS
POLITIQUE_STRICTE = "all separations required"
PAIRES = ("train|validation", "train|test", "validation|test")
CONTRAT_VERSION = "2"
SEUIL_QUASI_DOUBLON = 0.8
SEUIL_INCLUSION = 0.5
BALISE = re.compile(r"<\s*/?\s*(?:cv_data|job_offer)\b[^>]*>", re.IGNORECASE)
CV_OUVRE, CV_FERME, OFFRE_OUVRE, OFFRE_FERME = "<CV_DATA>", "</CV_DATA>", "<JOB_OFFER>", "</JOB_OFFER>"
TAILLES_PROTOCOLE = {"train": 4250, "validation": 500, "test": 250}
PAQUETS_REQUIS = ("torch", "transformers", "peft", "bitsandbytes", "accelerate", "safetensors", "tokenizers")
PAQUETS_ENREGISTRES = PAQUETS_REQUIS + ("numpy",)
VERROU_CLES = ("python",) + PAQUETS_ENREGISTRES

# Exit codes, documented in LISEZ-MOI.md.
OK = 0
REFUS_CUDA = 2
REFUS_DONNEES = 3
REFUS_LONGUEUR = 4
REFUS_ENVIRONNEMENT = 5
ECHEC_QUALIFICATION = 6
ARRETE = 7           # stop requested before the end: partial adapter saved, never a success

# Value used by the launcher -> matrix row that states where it comes from.
VALEURS = {
    "base": ("A1", BASE),
    "revision": ("A1", REVISION),
    "quant_type": ("Q1", "nf4"),
    "double_quant": ("Q2", True),
    "compute_dtype": ("Q3", "bfloat16"),
    "cibles": ("L1", list(PROJECTIONS)),
    "r": ("L2", 64),
    "alpha": ("L3", 128),
    "dropout": ("L4", 0.05),
    "parametres_lora_8b": ("L5", 167772160),
    "bias": ("L6", "none"),
    "epoques": ("O1", 3),
    "optim": ("O2", "paged_adamw_8bit"),
    "lr": ("O3", 2e-4),
    "scheduler": ("O3", "cosine"),
    "warmup_ratio": ("O4", 0.03),
    "lot": ("O5", 2),
    "accumulation": ("O5", 8),
    "max_grad_norm": ("O6", 0.3),
    "gradient_checkpointing": ("O7", True),
    "gabarit_sha256": ("O13", GABARIT_SHA256),
    "point_de_controle": ("O12", "dernier"),
    "tailles": ("D2", TAILLES_PROTOCOLE),
}


class Refus(Exception):
    def __init__(self, code: int, motif: str, details: Any = None):
        super().__init__(f"{motif} {json.dumps(details, ensure_ascii=False, default=str)[:1500] if details is not None else ''}")
        self.code, self.motif, self.details = code, motif, details


def sha256_octets(octets: bytes) -> str:
    return hashlib.sha256(octets).hexdigest()


def sha256_fichier(chemin: Path) -> str:
    return sha256_octets(Path(chemin).read_bytes())


def outils_sha256() -> dict:
    return {nom: sha256_fichier(p) for nom, p in OUTILS.items()}


def protocole() -> dict:
    """Launcher values with the status of their matrix row; a missing row stops everything."""
    m = json.loads(MATRICE.read_text(encoding="utf-8"))
    lignes = {l["id"]: l for l in m["lignes"]}
    out = {}
    for nom, (lid, valeur) in VALEURS.items():
        if lid not in lignes:
            raise Refus(REFUS_ENVIRONNEMENT, "ligne de matrice absente", {"valeur": nom, "ligne": lid})
        out[nom] = {"valeur": valeur, "ligne": lid, "statut": m["statuts"][lignes[lid]["statut"]]}
    return out


def gabarit_public() -> str:
    """Chat template of the pinned revision, read from the saved public metadata, hash-checked."""
    d = json.loads(PREUVE_BASE.read_text(encoding="utf-8"))
    if d["sha"] != REVISION:
        raise Refus(REFUS_ENVIRONNEMENT, "métadonnées publiques d'une autre révision", d["sha"])
    gabarit = d["config"]["tokenizer_config"]["chat_template"]
    if sha256_octets(gabarit.encode()) != GABARIT_SHA256:
        raise Refus(REFUS_ENVIRONNEMENT, "gabarit public inattendu")
    return gabarit


# --- Row contract and effective content -----------------------------------------------------

def valider_messages(ligne: Mapping[str, Any]) -> list[dict]:
    msgs = ligne.get("messages")
    roles = [m.get("role") if isinstance(m, dict) else None for m in msgs] if isinstance(msgs, list) else None
    if roles not in (["system", "user", "assistant"], ["user", "assistant"]):
        raise Refus(REFUS_DONNEES, "messages_hors_format", {"pair_id": ligne.get("pair_id"), "roles": roles})
    if not all(isinstance(m.get("content"), str) and m["content"].strip() for m in msgs):
        raise Refus(REFUS_DONNEES, "message_vide", ligne.get("pair_id"))
    return msgs


def _blocs(user: str) -> dict[str, str]:
    """Parse the delimiter tags of the user message; exactly one block per kind, no nesting."""
    balises = [(m.group(0), m.start(), m.end()) for m in BALISE.finditer(user)]
    sequence = [b[0] for b in balises]
    permises = ([CV_OUVRE, CV_FERME], [OFFRE_OUVRE, OFFRE_FERME, CV_OUVRE, CV_FERME],
                [CV_OUVRE, CV_FERME, OFFRE_OUVRE, OFFRE_FERME])
    if sequence not in permises:
        raise Refus(REFUS_DONNEES, "structure_des_balises", sequence)
    return {balises[i][0]: user[balises[i][2]:balises[i + 1][1]] for i in range(0, len(balises), 2)}


def verifier_contrat(ligne: Mapping[str, Any]) -> None:
    """The audited cv_text and offer_text must be exactly the blocks the model receives."""
    msgs = valider_messages(ligne)
    pid = ligne.get("pair_id")
    cv, offre = ligne.get("cv_text"), ligne.get("offer_text")
    if not isinstance(cv, str) or not cv.strip():
        raise Refus(REFUS_DONNEES, "cv_text_absent", pid)
    if offre is not None and (not isinstance(offre, str) or not offre.strip()):
        raise Refus(REFUS_DONNEES, "offer_text_vide", pid)
    if BALISE.search(cv) or (offre and BALISE.search(offre)):
        raise Refus(REFUS_DONNEES, "delimiteur_litteral_dans_les_donnees", pid)
    if any(BALISE.search(m["content"]) for m in msgs if m["role"] != "user"):
        raise Refus(REFUS_DONNEES, "balise_hors_message_utilisateur", pid)
    blocs = _blocs(msgs[-2]["content"])
    if blocs.get(CV_OUVRE) != cv:
        raise Refus(REFUS_DONNEES, "cv_text_absent_du_message_utilisateur", pid)
    if (OFFRE_OUVRE in blocs) != (offre is not None) or (offre is not None and blocs[OFFRE_OUVRE] != offre):
        raise Refus(REFUS_DONNEES, "offer_text_absent_du_message_utilisateur", pid)


def contenu_effectif(ligne: Mapping[str, Any]) -> str:
    msgs = valider_messages(ligne)
    return msgs[-2]["content"] + "\n" + msgs[-1]["content"]


def texte_presente(ligne: Mapping[str, Any]) -> str:
    """Everything the model is shown for this row, system message included."""
    return "\n".join(m["content"] for m in valider_messages(ligne))


def fragments(texte: str) -> set[str]:
    """64-bit hashes of the 5-word fragments used by the audit (same normalisation)."""
    return {hashlib.sha256(s.encode()).hexdigest()[:16] for s in _shingles(texte)}


def documents(ligne: Mapping[str, Any]) -> list[tuple[str, str]]:
    docs = [("cv_text", ligne["cv_text"])]
    if ligne.get("offer_text") is not None:
        docs.append(("offer_text", ligne["offer_text"]))
    return docs


def inclusions(docs: list[tuple[Any, set]], textes: list[tuple[Any, set]], seuil: float = SEUIL_INCLUSION) -> list[dict]:
    """(doc, text) pairs where at least `seuil` of the doc's fragments are in the text.
    Indexes the smaller side, so memory stays bounded by it."""
    trouves = []
    if sum(len(s) for _, s in docs) <= sum(len(s) for _, s in textes):
        index = defaultdict(list)
        for i, (_, s) in enumerate(docs):
            for h in s:
                index[h].append(i)
        for et, s in textes:
            for i, n in Counter(i for h in s for i in index.get(h, ())).items():
                if docs[i][1] and n / len(docs[i][1]) >= seuil:
                    trouves.append({"document": docs[i][0], "texte": et, "part": round(n / len(docs[i][1]), 4)})
    else:
        index = defaultdict(list)
        for j, (_, s) in enumerate(textes):
            for h in s:
                index[h].append(j)
        for ed, s in docs:
            for j, n in Counter(j for h in s for j in index.get(h, ())).items():
                if s and n / len(s) >= seuil:
                    trouves.append({"document": ed, "texte": textes[j][0], "part": round(n / len(s), 4)})
    return trouves


def _docs(lignes: list[dict]) -> list[tuple[Any, set]]:
    return [((l["pair_id"], champ), fragments(t)) for l in lignes for champ, t in documents(l)]


def _textes(lignes: list[dict]) -> list[tuple[Any, set]]:
    return [(l["pair_id"], fragments(texte_presente(l))) for l in lignes]


def empreinte_conversation(ligne: Mapping[str, Any]) -> str:
    return sha256_octets(json.dumps(valider_messages(ligne), ensure_ascii=False, sort_keys=True).encode())


def empreinte_utilisateur(ligne: Mapping[str, Any]) -> str:
    return sha256_octets(valider_messages(ligne)[-2]["content"].encode())


def controler_structure(splits: Mapping[str, list[dict]]) -> dict:
    """Every row: valid contract and a non-empty pair_id, unique across all given splits."""
    vus: dict[str, str] = {}
    for nom, lignes in splits.items():
        for i, l in enumerate(lignes):
            pid = l.get("pair_id")
            if not isinstance(pid, str) or not pid.strip():
                raise Refus(REFUS_DONNEES, "pair_id_manquant", {"jeu": nom, "ligne": i})
            if pid in vus:
                raise Refus(REFUS_DONNEES, "pair_id_en_double", {"pair_id": pid, "jeux": [vus[pid], nom]})
            vus[pid] = nom
            verifier_contrat(l)
    return {nom: len(l) for nom, l in splits.items()}


def audit_contenu(splits: Mapping[str, list[dict]], seuil: float = SEUIL_QUASI_DOUBLON) -> dict:
    """Exact and near duplicates of the effective content between every pair of splits."""
    derives = {n: [{"pair_id": l["pair_id"], "texte": contenu_effectif(l)} for l in ls] for n, ls in splits.items()}
    docs = {n: _docs(ls) for n, ls in splits.items()}
    textes = {n: _textes(ls) for n, ls in splits.items()}
    paires = {}
    for (na, a), (nb, b) in combinations(splits.items(), 2):
        quasi = find_near_duplicates(derives[na], derives[nb], seuil, text_key="texte")
        incl = inclusions(docs[nb], textes[na]) + inclusions(docs[na], textes[nb])
        paires[f"{na}|{nb}"] = {
            "utilisateurs_identiques": len({empreinte_utilisateur(l) for l in a} & {empreinte_utilisateur(l) for l in b}),
            "conversations_identiques": len({empreinte_conversation(l) for l in a} & {empreinte_conversation(l) for l in b}),
            "quasi_doublons": len(quasi), "exemples": quasi[:20],
            "inclusions": len(incl), "exemples_inclusions": incl[:20],
        }
    propre = all(p["utilisateurs_identiques"] == p["conversations_identiques"] == p["quasi_doublons"]
                 == p["inclusions"] == 0 for p in paires.values())
    return {"contrat_version": CONTRAT_VERSION, "seuil": seuil, "seuil_inclusion": SEUIL_INCLUSION,
            "texte": "quasi-doublons : utilisateur + assistant, système exclu ; inclusions : tout le texte présenté",
            "paires": paires, "propre": propre}


# --- Data: custodian side -------------------------------------------------------------------

def lire_jsonl(chemin: Path) -> tuple[list[dict], str, bytes]:
    """One read: the hashed bytes are the parsed bytes."""
    octets = Path(chemin).read_bytes()
    lignes = [json.loads(l) for l in octets.decode("utf-8").splitlines() if l.strip()]
    return lignes, sha256_octets(octets), octets


def empreinte_cle(cle: str, valeur: Any) -> str:
    return sha256_octets(f"{cle}\x1f{valeur}".encode())


def empreintes(lignes: Iterable[Mapping[str, Any]]) -> dict:
    lignes = list(lignes)
    return {"manifest_sha256": manifest_hash(lignes), "taille": len(lignes),
            "couverture": {k: sum(l.get(k) not in (None, "") for l in lignes) for k in CLES_EMPREINTE},
            "distincts": {k: len({l[k] for l in lignes if l.get(k) not in (None, "")}) for k in CLES_EMPREINTE},
            "cles": {k: sorted({empreinte_cle(k, l[k]) for l in lignes if l.get(k) not in (None, "")})
                     for k in CLES_EMPREINTE},
            "contenus": {"utilisateur": sorted({empreinte_utilisateur(l) for l in lignes}),
                         "conversation": sorted({empreinte_conversation(l) for l in lignes})},
            "documents": [{"champ": champ, "fragments": sorted(fragments(t))} for l in lignes for champ, t in documents(l)]}


def _ecrire(chemin: Path, objet: Any) -> bytes:
    octets = (json.dumps(objet, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()
    chemin.write_bytes(octets)
    return octets


def sceller(train: Path, validation: Path, test: Path, sortie: Path) -> dict:
    """Custodian: contract, strict audits of the three splits, test fingerprints, sealing record."""
    lus = {nom: lire_jsonl(p) for nom, p in (("train", train), ("validation", validation), ("test", test))}
    splits = {nom: l[0] for nom, l in lus.items()}
    controler_structure(splits)
    sortie.mkdir(parents=True, exist_ok=False)
    rapport = audit_splits(splits)
    rapport["contenu_modele"] = audit_contenu(splits)
    rapport["manifest_sha256"] = {nom: manifest_hash(l[0]) for nom, l in lus.items()}
    rapport["fichiers_sha256"] = {nom: l[1] for nom, l in lus.items()}
    octets_audit = _ecrire(sortie / "audit.json", rapport)
    if not (rapport["clean"] and rapport["contenu_modele"]["propre"]):
        raise Refus(REFUS_DONNEES, "audit de séparation non propre ; rien n'est scellé",
                    {"identifiants": rapport["violations"], "contenu": rapport["contenu_modele"]["paires"]})
    octets_empreintes = _ecrire(sortie / "empreintes_test.json", empreintes(splits["test"]))
    scellement = {
        "fichiers_sha256": {"train": lus["train"][1], "validation": lus["validation"][1]},
        "manifest_sha256": rapport["manifest_sha256"],
        "tailles": rapport["sizes"],
        "audit_sha256": sha256_octets(octets_audit),
        "empreintes_test_sha256": sha256_octets(octets_empreintes),
        "outils_sha256": outils_sha256(),
        "contrat_version": CONTRAT_VERSION,
        "date": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    _ecrire(sortie / "scellement.json", scellement)
    return scellement


# --- Data: launcher side --------------------------------------------------------------------

def lier(train: Path, validation: Path, audit: Path, empreintes_test: Path, scellement: Path,
         tailles_attendues: Mapping[str, int] | None = None) -> tuple[list[dict], list[dict], dict]:
    """Bind the rows actually loaded to the sealing and the audit; raise Refus otherwise.

    The caller must train on the returned lists, never reopen the paths."""
    tr, sha_tr, _ = lire_jsonl(train)
    va, sha_va, _ = lire_jsonl(validation)
    octets_audit, octets_emp = Path(audit).read_bytes(), Path(empreintes_test).read_bytes()
    sc = json.loads(Path(scellement).read_text(encoding="utf-8"))
    au, emp = json.loads(octets_audit), json.loads(octets_emp)
    controles = []

    def exiger(condition: bool, nom: str, details: Any = None) -> None:
        if not condition:
            raise Refus(REFUS_DONNEES, nom, details)
        controles.append(nom)

    exiger(sc.get("outils_sha256") == outils_sha256() and sc.get("contrat_version") == CONTRAT_VERSION,
           "outils_identiques_au_scellement", {"scelles": sc.get("outils_sha256"), "actuels": outils_sha256()})
    exiger(sc["fichiers_sha256"] == {"train": sha_tr, "validation": sha_va}, "fichiers_identiques_au_scellement",
           {"charges": {"train": sha_tr, "validation": sha_va}, "scelles": sc["fichiers_sha256"]})
    exiger(sha256_octets(octets_audit) == sc["audit_sha256"], "audit_identique_au_scellement")
    exiger(sha256_octets(octets_emp) == sc["empreintes_test_sha256"], "empreintes_test_identiques_au_scellement")
    recalc = {"train": manifest_hash(tr), "validation": manifest_hash(va)}
    for nom in ("train", "validation"):
        exiger(recalc[nom] == au["manifest_sha256"].get(nom) == sc["manifest_sha256"].get(nom),
               f"lignes_{nom}_identiques_a_l_audit", {"recalcule": recalc[nom], "audit": au["manifest_sha256"].get(nom)})
        exiger(au.get("fichiers_sha256", {}).get(nom) == sc["fichiers_sha256"][nom], f"fichier_{nom}_nomme_par_l_audit")
    exiger(au["manifest_sha256"].get("test") == emp["manifest_sha256"] == sc["manifest_sha256"].get("test"),
           "test_audite_identique_aux_empreintes")
    exiger(au["sizes"] == {"train": len(tr), "validation": len(va), "test": emp["taille"]} == sc["tailles"],
           "tailles_coherentes", au["sizes"])
    exiger(au.get("policy") == POLITIQUE_STRICTE and au.get("clean") is True, "audit_strict_et_propre")
    exiger(set(au["checks"]) == set(PAIRES), "audit_des_trois_paires", sorted(au["checks"]))
    statuts = {f"{paire}:{cle}": c["status"] for paire, cs in au["checks"].items() for cle, c in cs.items()}
    exiger(all(s == "disjoint_verified" for s in statuts.values()), "toutes_separations_verifiees",
           {k: s for k, s in statuts.items() if s != "disjoint_verified"})
    exiger(not any(au["near_duplicates"].values()), "aucun_quasi_doublon_de_cv_dans_l_audit")
    cm = au.get("contenu_modele") or {}
    exiger(cm.get("contrat_version") == CONTRAT_VERSION and cm.get("seuil") == SEUIL_QUASI_DOUBLON
           and cm.get("seuil_inclusion") == SEUIL_INCLUSION
           and set(cm.get("paires", {})) == set(PAIRES) and cm.get("propre") is True
           and all(p["utilisateurs_identiques"] == p["conversations_identiques"] == p["quasi_doublons"]
                   == p.get("inclusions") == 0 for p in cm["paires"].values()),
           "contenu_effectif_audite_sans_doublon", cm.get("paires"))
    exiger(controler_structure({"train": tr, "validation": va}) == {"train": len(tr), "validation": len(va)},
           "contrat_des_lignes_chargees")
    propre = audit_splits({"train": tr, "validation": va})
    exiger(propre["clean"] and all(c["status"] == "disjoint_verified" for c in propre["checks"]["train|validation"].values()),
           "audit_train_validation_recalcule", propre["violations"])
    exiger(audit_contenu({"train": tr, "validation": va})["propre"], "contenu_train_validation_recalcule")
    n = emp["taille"]
    exiger(all(emp["couverture"].get(k) == n and emp["distincts"].get(k, 0) >= 1 for k in CLES_EMPREINTE)
           and emp["distincts"]["pair_id"] == n and len(emp["cles"]["pair_id"]) == n
           and len(emp["contenus"]["utilisateur"]) >= 1 and len(emp["contenus"]["conversation"]) >= 1,
           "empreintes_test_couvrent_chaque_ligne", {"taille": n, "couverture": emp.get("couverture")})
    charges = empreintes(tr + va)
    communs = {k: len(set(charges["cles"][k]) & set(emp["cles"][k])) for k in CLES_EMPREINTE}
    communs.update({f"contenu_{k}": len(set(charges["contenus"][k]) & set(emp["contenus"][k])) for k in emp["contenus"]})
    exiger(not any(communs.values()), "aucune_cle_ni_contenu_commun_avec_le_test", communs)
    docs_test = emp.get("documents", [])
    exiger(sum(d["champ"] == "cv_text" for d in docs_test) == n and all(d["fragments"] for d in docs_test),
           "empreintes_test_couvrent_chaque_document", len(docs_test))
    incl = inclusions([((i, d["champ"]), set(d["fragments"])) for i, d in enumerate(docs_test)], _textes(tr + va))
    exiger(not incl, "aucun_document_du_test_inclus", incl[:10])
    if tailles_attendues is not None:
        reel = {"train": len(tr), "validation": len(va), "test": n}
        exiger(reel == dict(tailles_attendues), "tailles_du_protocole", {"reel": reel, "attendu": dict(tailles_attendues)})
    rapport = {"controles": controles, "fichiers_sha256": {"train": sha_tr, "validation": sha_va},
               "manifest_sha256": {**recalc, "test": emp["manifest_sha256"]},
               "audit_sha256": sc["audit_sha256"], "empreintes_test_sha256": sc["empreintes_test_sha256"],
               "scellement_sha256": sha256_fichier(Path(scellement)), "outils_sha256": sc["outils_sha256"],
               "contrat_version": CONTRAT_VERSION, "tailles": au["sizes"]}
    return tr, va, rapport


# --- Template, labels, lengths --------------------------------------------------------------

def verifier_gabarit(tokenizer, remplacer: bool = False) -> dict:
    """The tokenizer must carry the pinned template; a local copy may be given it explicitly."""
    propre = tokenizer.chat_template or ""
    sha_propre = sha256_octets(propre.encode())
    if sha_propre != GABARIT_SHA256:
        if not remplacer:
            raise Refus(REFUS_ENVIRONNEMENT, "gabarit de conversation différent de celui de la révision fixée",
                        {"obtenu": sha_propre, "attendu": GABARIT_SHA256})
        tokenizer.chat_template = gabarit_public()
    return {"gabarit_d_origine_sha256": sha_propre, "gabarit_utilise_sha256": GABARIT_SHA256,
            "gabarit_remplace": sha_propre != GABARIT_SHA256}


def encoder(tokenizer, messages: list[dict], masque: str) -> tuple[list[int], list[int]]:
    """Token ids and labels, aligned (the model shifts them). Nothing is truncated here."""
    if masque not in ("assistant", "complet"):
        raise ValueError(masque)
    prefixe = tokenizer.apply_chat_template(messages[:-1], tokenize=False, add_generation_prompt=True)
    complet = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=False)
    eot, bos = tokenizer.convert_tokens_to_ids(EOT), tokenizer.bos_token_id
    if not complet.startswith(prefixe) or not complet.endswith(EOT):
        raise Refus(REFUS_ENVIRONNEMENT, "gabarit_incompatible : le texte complet doit prolonger l'invite et finir par <|eot_id|>")
    ids_prefixe = tokenizer(prefixe, add_special_tokens=False)["input_ids"]
    ids = tokenizer(complet, add_special_tokens=False)["input_ids"]
    if ids[:len(ids_prefixe)] != ids_prefixe or len(ids) <= len(ids_prefixe):
        raise Refus(REFUS_DONNEES, "frontiere_de_jetons_instable")
    if ids[0] != bos or ids.count(bos) != 1 or ids[-1] != eot:
        raise Refus(REFUS_DONNEES, "jetons_speciaux_inattendus", {"premier": ids[0], "dernier": ids[-1]})
    labels = [IGNORE] * len(ids_prefixe) + ids[len(ids_prefixe):] if masque == "assistant" else list(ids)
    return ids, labels


def preparer(tokenizer, lignes: list[dict], masque: str, longueur_max: int, troncature: str) -> tuple[list[dict], dict]:
    """Encode every row; rows over the limit are refused (default) or excluded and listed."""
    if troncature not in ("refuser", "exclure"):
        raise ValueError(troncature)
    exemples, trop_longs = [], []
    for ligne in lignes:
        ids, labels = encoder(tokenizer, valider_messages(ligne), masque)
        if len(ids) > longueur_max:
            trop_longs.append({"pair_id": ligne["pair_id"], "jetons": len(ids)})
            continue
        exemples.append({"pair_id": ligne["pair_id"], "input_ids": ids, "labels": labels})
    if trop_longs and troncature == "refuser":
        raise Refus(REFUS_LONGUEUR, "exemples_plus_longs_que_la_limite", {"nombre": len(trop_longs), "exemples": trop_longs[:50]})
    if not exemples:
        raise Refus(REFUS_DONNEES, "aucun_exemple_dans_la_limite")
    longueurs = [len(e["input_ids"]) for e in exemples]
    supervises = [sum(l != IGNORE for l in e["labels"][1:]) for e in exemples]
    if min(supervises) == 0:
        raise Refus(REFUS_DONNEES, "exemple_sans_jeton_supervise")
    return exemples, {
        "masque": masque, "longueur_max": longueur_max, "troncature": troncature, "tronques": 0,
        "exemples": len(exemples), "exclus": len(trop_longs), "exclus_detail": trop_longs,
        "jetons": {"min": min(longueurs), "mediane": statistics.median(longueurs), "max": max(longueurs), "total": sum(longueurs)},
        "jetons_supervises": {"min": min(supervises), "total": sum(supervises)},
    }


def assembler(lot: list[Mapping[str, list[int]]], pad_id: int) -> dict[str, list[list[int]]]:
    """Right padding; padded positions are masked by position, never by token id."""
    n = max(len(e["input_ids"]) for e in lot)
    return {
        "input_ids": [e["input_ids"] + [pad_id] * (n - len(e["input_ids"])) for e in lot],
        "attention_mask": [[1] * len(e["input_ids"]) + [0] * (n - len(e["input_ids"])) for e in lot],
        "labels": [e["labels"] + [IGNORE] * (n - len(e["labels"])) for e in lot],
    }


# --- Environment ----------------------------------------------------------------------------

def versions_installees() -> dict:
    import importlib.metadata as md
    import platform
    out = {"python": platform.python_version()}
    for p in VERROU_CLES[1:]:
        try:
            out[p] = md.version(p)
        except md.PackageNotFoundError:
            out[p] = None
    return out


def creer_verrou(installees: Mapping[str, Any]) -> dict:
    manquants = [k for k in VERROU_CLES if not installees.get(k)]
    if manquants:
        raise Refus(REFUS_ENVIRONNEMENT, "verrou_impossible_paquets_absents", manquants)
    return {"versions": {k: installees[k] for k in VERROU_CLES}}


def ecarts_environnement(installees: Mapping[str, Any], verrou: Any) -> list[str]:
    """Empty only if every required key is locked to a non-empty version equal to the installed one."""
    ecarts = [f"paquet requis absent : {p}" for p in PAQUETS_REQUIS if not installees.get(p)]
    versions = verrou.get("versions") if isinstance(verrou, dict) else None
    if not isinstance(versions, dict):
        return ecarts + ["verrou absent ou mal formé"]
    for k in VERROU_CLES:
        v = versions.get(k)
        if not isinstance(v, str) or not v.strip():
            ecarts.append(f"verrou incomplet : {k}")
        elif installees.get(k) != v:
            ecarts.append(f"{k} : installé {installees.get(k)}, verrou {v}")
    ecarts += [f"clé inconnue dans le verrou : {k}" for k in versions if k not in VERROU_CLES]
    return ecarts


# --- Schedule and stops ---------------------------------------------------------------------

def mises_a_jour_par_epoque(n: int, lot: int, accumulation: int) -> tuple[int, int]:
    """(floor, ceil) of optimizer updates per epoch; which one applies depends on the library."""
    micro = math.ceil(n / lot)
    return micro // accumulation, math.ceil(micro / accumulation)


def pas_echauffement(total: int, ratio: float) -> int:
    return math.ceil(total * ratio)


def lr_attendu(pas: int, total: int, echauffement: int, lr: float) -> float:
    """Linear warm-up then half-cosine to zero, as transformers' get_cosine_schedule_with_warmup."""
    if pas < echauffement:
        return lr * pas / max(1, echauffement)
    progression = (pas - echauffement) / max(1, total - echauffement)
    return lr * max(0.0, 0.5 * (1.0 + math.cos(math.pi * progression)))


def ecarts_lr(appliques: list[dict], total: int, echauffement: int, lr: float, tol: float = 1e-9) -> list[dict]:
    """Learning rates read in the optimizer just before each update, against the schedule.

    Each entry: {"pas_completes": k, "lr": x}, read before update k + 1, which must use the
    schedule value at k. Logged rates are not used: transformers 5.22.1 logs the rate read
    before the scheduler step (trainer.py:1918), older versions after it."""
    ecarts = [{"pas_completes": a["pas_completes"], "applique": a["lr"],
               "attendu": lr_attendu(a["pas_completes"], total, echauffement, lr)}
              for a in appliques
              if abs(a["lr"] - lr_attendu(a["pas_completes"], total, echauffement, lr)) > tol * max(lr, 1e-30)]
    if not appliques:
        ecarts.append({"motif": "aucun taux relevé"})
    return ecarts


def motif_arret(fichier: Path | None, echeance: float | None, maintenant: float, signal_recu: bool) -> str | None:
    if signal_recu:
        return "sigterm"
    if fichier is not None and Path(fichier).exists():
        return "fichier_arret"
    if echeance is not None and maintenant >= echeance:
        return "echeance"
    return None


def parametres_lora(cfg: Mapping[str, int], r: int, cibles: Iterable[str] = PROJECTIONS, avec_lm_head: bool = False) -> int:
    h, inter = cfg["hidden_size"], cfg["intermediate_size"]
    kv = h // cfg["num_attention_heads"] * cfg["num_key_value_heads"]
    formes = {"q_proj": (h, h), "k_proj": (h, kv), "v_proj": (h, kv), "o_proj": (h, h),
              "gate_proj": (h, inter), "up_proj": (h, inter), "down_proj": (inter, h)}
    total = cfg["num_hidden_layers"] * sum(r * sum(formes[c]) for c in cibles)
    return total + (r * (h + cfg["vocab_size"]) if avec_lm_head else 0)


# --- Synthetic toy data (never a CV) --------------------------------------------------------

def donnees_jouet(tailles: Mapping[str, int], graine: int, mots_cv: int = 40) -> dict[str, list[dict]]:
    """Random-word rows following the row contract. No real content."""
    rng = random.Random(graine)
    vocab = [f"mot{k}" for k in range(2000)]
    out = {}
    for split, n in tailles.items():
        lignes = []
        for i in range(n):
            cv = " ".join(rng.choice(vocab) for _ in range(mots_cv))
            offre = " ".join(rng.choice(vocab) for _ in range(8))
            reponse = json.dumps({"score": round(rng.random(), 3), "preuves": cv.split()[:2]}, ensure_ascii=False)
            lignes.append({
                "pair_id": f"{split}-{i}", "candidate_id": f"cand-{split}-{i}", "offer_id": f"off-{split}-{i}",
                "mission_id": f"mis-{split}-{i}", "template_id": f"tpl-{split}-{i}", "cv_text": cv, "offer_text": offre,
                "messages": [
                    {"role": "system", "content": "Assistant de test. Réponds en JSON."},
                    {"role": "user", "content": f"<JOB_OFFER>{offre}</JOB_OFFER>\n<CV_DATA>{cv}</CV_DATA>"},
                    {"role": "assistant", "content": reponse},
                ],
            })
        out[split] = lignes
    return out


def ecrire_jsonl(chemin: Path, lignes: Iterable[Mapping[str, Any]]) -> str:
    octets = "".join(json.dumps(l, ensure_ascii=False, sort_keys=True) + "\n" for l in lignes).encode()
    Path(chemin).write_bytes(octets)
    return sha256_octets(octets)
