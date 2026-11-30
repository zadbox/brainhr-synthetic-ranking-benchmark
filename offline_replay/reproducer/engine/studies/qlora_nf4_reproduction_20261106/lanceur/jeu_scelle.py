#!/usr/bin/env python3
"""A sealed set and the inputs of its test, checked against their sealing before anything is
loaded; the fingerprint of the training instructions (system messages). No torch, no network: the
pod's system Python runs it before any installation.

The answers of the test never go to the pod (PLAN_SCELLEMENT_PILOTE.md). The pod receives
train.jsonl, validation.jsonl and scelle/ (audit.json, empreintes_test.json, scellement.json),
and apart from them the test INPUTS: each test row without its answer, made locally by the
custodian from the sealed test.

Custodian, locally, with the whole sealed set (test included):
  python3 -I -B jeu_scelle.py verifier-local --dossier JEU [--consigne SHA256]
  python3 -I -B jeu_scelle.py consigne --dossier JEU
  python3 -I -B jeu_scelle.py entrees --dossier JEU --sortie ENTREES
Pod, with the set sent (never test.jsonl) and the inputs:
  python3 -I -B jeu_scelle.py verifier --dossier JEU --consigne SHA256 [--sortie RAPPORT.json]
  python3 -I -B jeu_scelle.py verifier-entrees --entrees ENTREES --scellement-dir JEU/scelle [--sortie RAPPORT.json]

Checks of the set: sealing tools and row contract of this code; audit and test fingerprints are
the files the sealing names; train and validation are the files the sealing names, their rows give
the sealed row manifests and sizes; with the test (locally only), the test is the file the audit
names, its rows give the sealed manifest, which is also the one of the test fingerprints. On the
pod, a test.jsonl next to the set is refused: it carries the answers.

« consigne »: SHA-256 of the canonical JSON of the distinct system messages of train and of
validation (the instructions the model is trained with). It is an experimental choice: the
operator states it, nothing chooses it here.

Inputs (« entrees »): ENTREES holds exactly entrees_test.jsonl, one line per test row in the sealed
order, {"pair_id": ..., "messages": [system?, user]}, and entrees_test.json, its manifest:
SHA-256 of scellement.json and of the inputs file, the sealed test manifest and size, and for each
line its pair_id and the SHA-256 of its messages (empreinte_entree). The pod checks, with no
answer at hand: only those two files; only pair_id and messages, roles system then user, no
answer; the file and each line as the manifest says; the manifest made for this sealing; every
pair_id and every user message among the sealed test fingerprints (empreintes_test.json, keys and
user contents), each sealed row present once. Not checkable on the pod, checked by the local
evaluation (which has the test): that each input is paired with its own pair_id and carries its
own system message; predictions carry « entree_sha256 » for that.

Policy: the one written in scellement.json. None is the strict path of protocole.py (tools of
protocole.OUTILS); « extract_exploratoire_v1 » is scellement_extract.py and « rjdb_substitution_v1 »
is scellement_rjdb.py and « mixte_v1 » is scellement_mixte.py and « quatre_roles_v1 » is
scellement_quatre_roles.py (their tools include that file); these sealings wrote the inputs themselves and
record their SHA-256 and per-row fingerprints in scellement.json: on the pod the inputs must then also
equal that record. Any other policy is refused.

A refusal is P.Refus with code 3 (data); the command exits with that code.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import sys
from pathlib import Path

# Under python -I the script's own directory is not on sys.path; add it explicitly.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import protocole as P  # noqa: E402
import scellement_extract as SE  # noqa: E402
import scellement_rjdb as SR  # noqa: E402
import scellement_mixte as SM  # noqa: E402
import scellement_quatre_roles as SQ  # noqa: E402
import scellement_unifie as SU  # noqa: E402
import scellement_fusion as SF  # noqa: E402

DISPOSITION = {"train": "train.jsonl", "validation": "validation.jsonl", "test": "test.jsonl",
               "audit": "scelle/audit.json", "empreintes": "scelle/empreintes_test.json",
               "scellement": "scelle/scellement.json"}
SPLITS_CONSIGNE = ("train", "validation")
FICHIER_ENTREES, MANIFESTE_ENTREES = "entrees_test.jsonl", "entrees_test.json"
# Policies whose sealing writes the test inputs itself; the suffix names the controls of each.
ENTREES_SCELLEES = {SE.POLITIQUE: "extract", SR.POLITIQUE: "rjdb", SM.POLITIQUE: "mixte", SQ.POLITIQUE: "quatre_roles", SU.POLITIQUE: "unifie"}


def sha256_flux(chemin: Path) -> str:
    h = hashlib.sha256()
    with Path(chemin).open("rb") as f:
        for bloc in iter(lambda: f.read(8 << 20), b""):
            h.update(bloc)
    return h.hexdigest()


# SHA-256 of an input's messages (canonical JSON), the same function for both policies; also
# written by predire.py on each prediction, so that the local evaluation pairs every prediction
# with its own test row.
empreinte_entree = SE.empreinte_entree


def consignes(lignes_par_split: dict) -> dict:
    """The distinct system messages of train and of validation, and one fingerprint for both:
    SHA-256 of their canonical JSON. A row without a system message counts as « » (none)."""
    par_split = {}
    for nom in SPLITS_CONSIGNE:
        textes = set()
        for ligne in lignes_par_split.get(nom, []):
            msgs = ligne.get("messages") or []
            premier = msgs[0] if msgs and isinstance(msgs[0], dict) else {}
            textes.add(premier.get("content", "") if premier.get("role") == "system" else "")
        par_split[nom] = sorted(textes)
    canonique = json.dumps(par_split, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return {"sha256": hashlib.sha256(canonique.encode()).hexdigest(),
            "distinctes": {nom: len(v) for nom, v in par_split.items()},
            "sans_consigne_systeme": {nom: sum(1 for t in v if t == "") for nom, v in par_split.items()}}


def _exiger(condition: bool, motif: str, details, rapport: dict) -> None:
    if not condition:
        raise P.Refus(P.REFUS_DONNEES, motif, details)
    rapport["controles"].append(motif)


def _lire_scellement(chemins: dict) -> tuple:
    manquants = [str(p) for p in chemins.values() if not p.is_file()]
    if manquants:
        raise P.Refus(P.REFUS_DONNEES, "jeu_scelle_incomplet", manquants)
    try:
        return tuple(json.loads(chemins[k].read_text(encoding="utf-8")) for k in ("scellement", "audit", "empreintes"))
    except (OSError, ValueError) as exc:
        raise P.Refus(P.REFUS_DONNEES, "scellement_illisible", str(exc))


def outils_de_la_politique(sc: dict) -> dict:
    """The tools a sealing of this policy must name; an unknown policy is refused."""
    politique = sc.get("politique")
    if politique is None:
        return P.outils_sha256()
    if politique == SE.POLITIQUE:
        return SE.outils_sha256()
    if politique == SR.POLITIQUE:
        return SR.outils_sha256()
    if politique == SM.POLITIQUE:
        return SM.outils_sha256()
    if politique == SQ.POLITIQUE:
        return SQ.outils_sha256()
    if politique == SU.POLITIQUE:
        return SU.tools_hashes()
    if politique == SF.POLITIQUE:
        return SF.tools_hashes()
    raise P.Refus(P.REFUS_DONNEES, "politique_de_scellement_inconnue", politique)


def verifier_jeu(dossier: Path, consigne: str | None = None, avec_test: bool = False) -> dict:
    """The set against its sealing. Without « avec_test » (the pod), a test.jsonl beside the set is
    refused; with it (the custodian), the test is checked too. Returns the report, with the rows."""
    dossier = Path(dossier)
    seal_path = dossier / DISPOSITION["scellement"]
    if seal_path.is_file():
        try:
            seal_header = json.loads(seal_path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise P.Refus(P.REFUS_DONNEES, "scellement_illisible", str(exc)) from None
        if not isinstance(seal_header, dict):
            raise P.Refus(P.REFUS_DONNEES, "scellement_illisible", "objet JSON attendu")
        if seal_header.get("politique") == SU.POLITIQUE:
            return _verifier_jeu_unifie(dossier, avec_test, consigne)
        if seal_header.get("politique") == SF.POLITIQUE:
            return SF.verifier_jeu(dossier, avec_test, consigne)
    if not avec_test and (dossier / DISPOSITION["test"]).exists():
        raise P.Refus(P.REFUS_DONNEES, "test_complet_present_avec_le_jeu",
                      "les réponses du test ne vont jamais sur le pod : n'envoyer que train, validation et scelle/")
    noms = ("train", "validation") + (("test",) if avec_test else ())
    chemins = {k: dossier / DISPOSITION[k] for k in noms + ("audit", "empreintes", "scellement")}
    sc, au, emp = _lire_scellement(chemins)
    rapport = {"controles": [], "politique": sc.get("politique"), "fichiers_sha256": {k: sha256_flux(p) for k, p in chemins.items()}}
    f = rapport["fichiers_sha256"]
    outils = outils_de_la_politique(sc)
    _exiger(sc.get("outils_sha256") == outils and sc.get("contrat_version") == P.CONTRAT_VERSION,
            "outils_identiques_au_scellement", {"scelles": sc.get("outils_sha256"), "actuels": outils}, rapport)
    _exiger(f["audit"] == sc.get("audit_sha256"), "audit_identique_au_scellement", None, rapport)
    _exiger(f["empreintes"] == sc.get("empreintes_test_sha256"), "empreintes_test_identiques_au_scellement", None, rapport)
    lignes = {}
    for nom in noms:
        rangees, sha, _ = P.lire_jsonl(chemins[nom])
        lignes[nom] = rangees
        attendu = (au.get("fichiers_sha256") or {}).get("test") if nom == "test" else (sc.get("fichiers_sha256") or {}).get(nom)
        _exiger(sha == attendu, f"fichier_{nom}_identique_au_scellement", {"charge": sha, "scelle": attendu}, rapport)
        _exiger(P.manifest_hash(rangees) == (sc.get("manifest_sha256") or {}).get(nom),
                f"lignes_{nom}_identiques_au_scellement", None, rapport)
        _exiger(len(rangees) == (sc.get("tailles") or {}).get(nom), f"taille_{nom}_scellee",
                {"lignes": len(rangees), "scellee": (sc.get("tailles") or {}).get(nom)}, rapport)
    _exiger(emp.get("manifest_sha256") == (sc.get("manifest_sha256") or {}).get("test")
            and emp.get("taille") == (sc.get("tailles") or {}).get("test"), "empreintes_test_du_meme_test", None, rapport)
    rapport["tailles"] = {nom: len(v) for nom, v in lignes.items()}
    rapport["consignes"] = consignes(lignes)
    if consigne is not None:
        _exiger(consigne == rapport["consignes"]["sha256"], "consigne_differente_de_celle_declaree",
                {"declaree": consigne, "jeu": rapport["consignes"]["sha256"]}, rapport)
    rapport["lignes"] = lignes
    return rapport


def _verifier_jeu_unifie(dossier: Path, avec_test: bool, consigne: str | None = None) -> dict:
    if not avec_test and (dossier / "test.jsonl").exists():
        raise P.Refus(P.REFUS_DONNEES, "test_complet_present_avec_le_jeu", "les réponses du test restent locales")
    sc_path, au_path, fp_path = (dossier / DISPOSITION[k] for k in ("scellement", "audit", "empreintes"))
    sc, au, fp = _lire_scellement({"scellement": sc_path, "audit": au_path, "empreintes": fp_path})
    if not all(isinstance(value, dict) for value in (sc, au, fp)):
        raise P.Refus(P.REFUS_DONNEES, "scellement_illisible", "objets JSON attendus")
    _exiger(sc.get("politique") == au.get("politique") == fp.get("politique") == SU.POLITIQUE,
            "unified_policy_bound", None, {"controles": []})
    if sc.get("outils_sha256") != SU.tools_hashes() or sc.get("contract_version") != P.CONTRAT_VERSION:
        raise P.Refus(P.REFUS_DONNEES, "outils_unifies_modifies", None)
    if sc.get("sizes") != SU.TAILLES or au.get("tailles") != SU.TAILLES or fp.get("taille") != SU.TAILLES["test"]:
        raise P.Refus(P.REFUS_DONNEES, "unified_fixed_size_policy_mismatch", None)
    if sc.get("audit_sha256") != sha256_flux(au_path) or sc.get("empreintes_test_sha256") != sha256_flux(fp_path):
        raise P.Refus(P.REFUS_DONNEES, "audit_or_test_fingerprints_changed", None)
    names = ("train", "validation") + (("test",) if avec_test else ())
    rows_by = {}
    for name in names:
        rows, digest, _ = P.lire_jsonl(dossier / f"{name}.jsonl")
        if name != "test" and digest != sc["input_files_sha256"].get(name):
            raise P.Refus(P.REFUS_DONNEES, f"{name}_bytes_changed", None)
        if len(rows) != sc.get("sizes", {}).get(name):
            raise P.Refus(P.REFUS_DONNEES, f"{name}_size_changed", len(rows))
        for r in rows:
            SU._visible_row(r, name)
        row_sources = SU._source_rows(rows)
        for sid, source_rows in row_sources.items():
            from collections import Counter
            roles = Counter(r["fonction"] for r in source_rows)
            if {role: roles.get(role, 0) for role in SU.ROLES} != SU.EXPECTED[name][sid]:
                raise P.Refus(P.REFUS_DONNEES, f"{name}_source_role_counts_changed", sid)
        if name != "test" and {s: P.manifest_hash(v) for s, v in row_sources.items()} != sc.get("sourcewise_manifests", {}).get(name):
            raise P.Refus(P.REFUS_DONNEES, f"{name}_source_manifests_changed", None)
        rows_by[name] = rows
    if avec_test:
        inputs, expected = SU._test_inputs(rows_by["test"])
        data = ("".join(json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":")) + "\n" for x in inputs)).encode()
        expected["inputs_sha256"] = SU.sha256(data)
        if expected != fp:
            raise P.Refus(P.REFUS_DONNEES, "test_inputs_fingerprints_mismatch", None)
        if au.get("par_source", {}).get("test") != _test_counts(rows_by["test"]):
            raise P.Refus(P.REFUS_DONNEES, "test_composition_changed_locally", None)
    report = {"controles": ["policy", "tool_hashes", "sourcewise_manifests", "test_input_fingerprints"],
              "politique": SU.POLITIQUE, "tailles": {n: len(r) for n, r in rows_by.items()},
              "consignes": consignes(rows_by), "lignes": rows_by}
    if consigne is not None and consigne != report["consignes"]["sha256"]:
        raise P.Refus(P.REFUS_DONNEES, "consigne_differente_de_celle_declaree", None)
    return report


def _test_counts(rows):
    out = {}
    by = SU._source_rows(rows)
    for sid, sr in by.items():
        from collections import Counter
        c = Counter(r["fonction"] for r in sr)
        out[sid] = {"rows": len(sr), "roles": {role: c.get(role, 0) for role in SU.ROLES}}
    return out


def entree_de(ligne: dict) -> dict:
    """A test row without its answer: its pair_id and its messages up to the user message."""
    return {"pair_id": ligne["pair_id"], "messages": P.valider_messages(ligne)[:-1]}


def ecrire_entrees(dossier: Path, sortie: Path) -> dict:
    """Custodian, locally: the inputs of the sealed test and their manifest, in a new folder."""
    rapport = verifier_jeu(dossier, avec_test=True)
    if rapport["politique"] is not None:
        raise P.Refus(P.REFUS_DONNEES, "entrees_ecrites_par_le_scellement",
                      f"politique {rapport['politique']} : les entrées du test sont écrites et scellées par son propre "
                      "scellement (scellement_extract.py, scellement_rjdb.py, scellement_mixte.py ou scellement_quatre_roles.py)")
    sortie = Path(sortie)
    sortie.mkdir(parents=True, exist_ok=False)
    entrees = [entree_de(l) for l in rapport["lignes"]["test"]]
    texte = "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in entrees)
    (sortie / FICHIER_ENTREES).write_text(texte, encoding="utf-8")
    sc = json.loads((Path(dossier) / DISPOSITION["scellement"]).read_text(encoding="utf-8"))
    manifeste = {"scellement_sha256": rapport["fichiers_sha256"]["scellement"],
                 "test_manifest_sha256": sc["manifest_sha256"]["test"], "test_sha256": rapport["fichiers_sha256"]["test"],
                 "taille": len(entrees), "entrees_sha256": sha256_flux(sortie / FICHIER_ENTREES),
                 "lignes": [{"pair_id": e["pair_id"], "entree_sha256": empreinte_entree(e["messages"])} for e in entrees],
                 "cree_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
    (sortie / MANIFESTE_ENTREES).write_text(json.dumps(manifeste, ensure_ascii=False, indent=2), encoding="utf-8")
    return manifeste


# Fields allowed on a test input besides pair_id and messages, by policy: the mixed policy writes the source and
# the licence of each input (rights, axe 1, § 5.2); both strings, both present. Every other policy: none.
CHAMPS_ENTREE_EN_PLUS = {SM.POLITIQUE: {"source", "licence"}}


def _forme_entree(e, en_plus: frozenset | set = frozenset()) -> str | None:
    """Why an input line is not a bare input (or None): only pair_id and messages (and, for a policy that
    declares them, exactly the extra string fields « en_plus »), system then user, non-empty texts, never an
    answer."""
    if not isinstance(e, dict):
        return "ligne_qui_n_est_pas_un_objet"
    if set(e) != {"pair_id", "messages"} | set(en_plus) or not all(isinstance(e[k], str) and e[k].strip() for k in en_plus):
        return "champ_en_trop_ou_manquant"
    msgs = e["messages"]
    if not isinstance(msgs, list) or not all(isinstance(m, dict) and set(m) == {"role", "content"} for m in msgs):
        return "messages_hors_format"
    roles = [m["role"] for m in msgs]
    if "assistant" in roles:
        return "reponse_dans_les_entrees"
    if roles not in (["system", "user"], ["user"]):
        return "roles_inattendus"
    if not all(isinstance(m["content"], str) and m["content"].strip() for m in msgs):
        return "message_vide"
    if not isinstance(e["pair_id"], str) or not e["pair_id"].strip():
        return "pair_id_absent"
    return None


def verifier_entrees(dossier_entrees: Path, scellement_dir: Path) -> tuple[list[dict], dict]:
    """Pod: the test inputs against the sealing, with no answer at hand. Returns (inputs, report)."""
    dossier_entrees, sc_dir = Path(dossier_entrees), Path(scellement_dir)
    contenu = sorted(p.name for p in dossier_entrees.iterdir()) if dossier_entrees.is_dir() else None
    if contenu != sorted((FICHIER_ENTREES, MANIFESTE_ENTREES)):
        raise P.Refus(P.REFUS_DONNEES, "dossier_d_entrees_inattendu",
                      {"attendu": [FICHIER_ENTREES, MANIFESTE_ENTREES], "trouve": contenu})
    chemins = {"scellement": sc_dir / "scellement.json", "audit": sc_dir / "audit.json",
               "empreintes": sc_dir / "empreintes_test.json"}
    sc, _, emp = _lire_scellement(chemins)
    if sc.get('politique')==SF.POLITIQUE:
        return SF.verifier_entrees(dossier_entrees,scellement_dir)
    outils = outils_de_la_politique(sc)
    _exiger(sc.get("outils_sha256") == outils, "outils_identiques_au_scellement", None, {"controles": []})
    rapport = {"controles": [], "politique": sc.get("politique"), "fichiers_sha256": {**{k: sha256_flux(p) for k, p in chemins.items()},
                                                    "entrees": sha256_flux(dossier_entrees / FICHIER_ENTREES),
                                                    "manifeste_entrees": sha256_flux(dossier_entrees / MANIFESTE_ENTREES)}}
    f = rapport["fichiers_sha256"]
    _exiger(f["empreintes"] == sc.get("empreintes_test_sha256"), "empreintes_test_identiques_au_scellement", None, rapport)
    try:
        man = json.loads((dossier_entrees / MANIFESTE_ENTREES).read_text(encoding="utf-8"))
        entrees = [json.loads(l) for l in (dossier_entrees / FICHIER_ENTREES).read_text(encoding="utf-8").splitlines() if l.strip()]
    except ValueError as exc:
        raise P.Refus(P.REFUS_DONNEES, "entrees_illisibles", str(exc))
    if sc.get("politique") == SU.POLITIQUE:
        _verifier_entrees_unifiees(entrees, man, sc, emp, f, rapport)
        return entrees, rapport
    en_plus = CHAMPS_ENTREE_EN_PLUS.get(sc.get("politique"), set())
    formes = [(i, _forme_entree(e, en_plus)) for i, e in enumerate(entrees)]
    defauts = [{"ligne": i, "motif": m} for i, m in formes if m]
    if any(d["motif"] == "reponse_dans_les_entrees" for d in defauts):
        raise P.Refus(P.REFUS_DONNEES, "reponse_dans_les_entrees", defauts[:20])
    _exiger(not defauts, "entrees_sans_reponse_ni_champ_en_trop", defauts[:20], rapport)
    _exiger(man.get("scellement_sha256") == f["scellement"], "entrees_faites_pour_ce_scellement",
            {"manifeste": man.get("scellement_sha256"), "scellement": f["scellement"]}, rapport)
    _exiger(man.get("test_manifest_sha256") == (sc.get("manifest_sha256") or {}).get("test") == emp.get("manifest_sha256"),
            "entrees_du_test_scelle", None, rapport)
    _exiger(man.get("entrees_sha256") == f["entrees"], "fichier_d_entrees_identique_au_manifeste", None, rapport)
    taille = (sc.get("tailles") or {}).get("test")
    _exiger(len(entrees) == taille == emp.get("taille") == len(man.get("lignes") or []), "nombre_d_entrees_scelle",
            {"entrees": len(entrees), "scellee": taille}, rapport)
    lignes_man = man["lignes"]
    _exiger(all(m.get("pair_id") == e["pair_id"] and m.get("entree_sha256") == empreinte_entree(e["messages"])
                for m, e in zip(lignes_man, entrees)), "chaque_entree_identique_au_manifeste", None, rapport)
    cles = set((emp.get("cles") or {}).get("pair_id") or [])
    utilisateurs = set((emp.get("contenus") or {}).get("utilisateur") or [])
    hors = [e["pair_id"] for e in entrees if P.empreinte_cle("pair_id", e["pair_id"]) not in cles]
    _exiger(not hors, "identifiants_parmi_le_test_scelle", hors[:20], rapport)
    vus = [P.sha256_octets(e["messages"][-1]["content"].encode()) for e in entrees]
    _exiger(set(vus) <= utilisateurs, "messages_utilisateur_parmi_le_test_scelle",
            [e["pair_id"] for e, h in zip(entrees, vus) if h not in utilisateurs][:20], rapport)
    _exiger(len({e["pair_id"] for e in entrees}) == len(entrees) and set(vus) == utilisateurs,
            "chaque_ligne_scellee_une_fois", None, rapport)
    if sc.get("politique") in ENTREES_SCELLEES:
        suffixe = ENTREES_SCELLEES[sc["politique"]]
        ent = sc.get("entrees_test") or {}
        _exiger(ent.get("sha256") == f["entrees"] and man.get("politique") == sc["politique"],
                f"entrees_identiques_au_scellement_{suffixe}", {"scellees": ent.get("sha256"), "fichier": f["entrees"]}, rapport)
        _exiger(ent.get("lignes") == [{"pair_id": e["pair_id"], "entree_sha256": empreinte_entree(e["messages"])} for e in entrees],
                f"invites_identiques_au_scellement_{suffixe}", None, rapport)
    rapport["taille"] = len(entrees)
    rapport["consigne_test_sha256"] = hashlib.sha256(json.dumps(sorted({e["messages"][0]["content"] if e["messages"][0]["role"] == "system"
                                                                       else "" for e in entrees}), ensure_ascii=False).encode()).hexdigest()
    return entrees, rapport


def _verifier_entrees_unifiees(entrees, man, sc, fp, fichiers, rapport) -> None:
    expected_keys = {"pair_id", "fonction", "source_id", "messages"}
    bad = []
    for i, e in enumerate(entrees):
        if not isinstance(e, dict) or set(e) != expected_keys or not isinstance(e.get("messages"), list):
            bad.append(i)
            continue
        if (not isinstance(e["pair_id"], str) or not e["pair_id"] or e["source_id"] not in SU.SOURCES
                or e["fonction"] not in SU.ROLES or (e["source_id"] == "vision_1000" and e["fonction"] != "extract")
                or _forme_entree({"pair_id": e["pair_id"], "messages": e["messages"]}) is not None):
            bad.append(i)
    if bad:
        raise P.Refus(P.REFUS_DONNEES, "unified_inputs_invalid_or_answer_present", bad[:20])
    if fichiers["entrees"] != sc.get("test_inputs_sha256") or man.get("inputs_sha256") != fichiers["entrees"]:
        raise P.Refus(P.REFUS_DONNEES, "unified_inputs_file_hash_mismatch", None)
    if man.get("seal_sha256") != fichiers["scellement"] or man.get("policy") != SU.POLITIQUE:
        raise P.Refus(P.REFUS_DONNEES, "unified_inputs_not_bound_to_seal", None)
    expected = fp.get("inputs")
    if not isinstance(expected, list) or len(expected) != len(entrees) or man.get("lines") != expected:
        raise P.Refus(P.REFUS_DONNEES, "unified_input_manifest_mismatch", None)
    seen, counts = set(), {s: {r: 0 for r in SU.ROLES} for s in SU.SOURCES}
    for e, line in zip(entrees, expected):
        if e["pair_id"] in seen:
            raise P.Refus(P.REFUS_DONNEES, "duplicate_unified_input", e["pair_id"])
        seen.add(e["pair_id"])
        counts[e["source_id"]][e["fonction"]] += 1
        if (line.get("pair_id") != e["pair_id"] or line.get("source_id") != e["source_id"]
                or line.get("fonction") != e["fonction"]
                or line.get("entree_sha256") != SU.empreinte_messages(e["messages"])):
            raise P.Refus(P.REFUS_DONNEES, "unified_input_line_mismatch", e["pair_id"])
    if counts != fp.get("source_role_counts"):
        raise P.Refus(P.REFUS_DONNEES, "unified_input_role_counts_mismatch", counts)
    rapport["unified_input_counts"] = counts


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sous = p.add_subparsers(dest="mode", required=True)
    for nom in ("verifier", "verifier-local"):
        v = sous.add_parser(nom)
        v.add_argument("--dossier", required=True, type=Path)
        v.add_argument("--consigne", help="empreinte SHA-256 des consignes déclarée par l'opérateur")
        v.add_argument("--sortie", type=Path, help="rapport JSON ; jamais écrasé")
    c = sous.add_parser("consigne")
    c.add_argument("--dossier", required=True, type=Path)
    e = sous.add_parser("entrees")
    e.add_argument("--dossier", required=True, type=Path)
    e.add_argument("--sortie", required=True, type=Path, help="dossier créé ici ; jamais réutilisé")
    ve = sous.add_parser("verifier-entrees")
    ve.add_argument("--entrees", required=True, type=Path)
    ve.add_argument("--scellement-dir", required=True, type=Path)
    ve.add_argument("--sortie", type=Path, help="rapport JSON ; jamais écrasé")
    args = p.parse_args()
    try:
        if getattr(args, "sortie", None) is not None and args.sortie.exists():
            raise P.Refus(P.REFUS_ENVIRONNEMENT, "sortie_existante", str(args.sortie))
        if args.mode == "entrees":
            m = ecrire_entrees(args.dossier, args.sortie)
            print(json.dumps({"entrees": m["taille"], "entrees_sha256": m["entrees_sha256"]}))
            return P.OK
        if args.mode == "verifier-entrees":
            _, rapport = verifier_entrees(args.entrees, args.scellement_dir)
        elif args.mode == "consigne":
            rapport = verifier_jeu(args.dossier, None, avec_test=(args.dossier / DISPOSITION["test"]).exists())
            print(rapport["consignes"]["sha256"])
            return P.OK
        else:
            rapport = verifier_jeu(args.dossier, args.consigne, avec_test=args.mode == "verifier-local")
            rapport = {k: v for k, v in rapport.items() if k != "lignes"}
    except P.Refus as r:
        print(f"REFUS {r.code} {r}", file=sys.stderr)
        return r.code
    texte = json.dumps({"conforme": True, **rapport}, ensure_ascii=False, indent=2)
    if getattr(args, "sortie", None) is not None:
        args.sortie.write_text(texte, encoding="utf-8")
    print(texte)
    return P.OK


if __name__ == "__main__":
    raise SystemExit(main())
