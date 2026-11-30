#!/usr/bin/env python3
"""QLoRA NF4 launcher for the BrainHR-FT reproduction (values and provenance: ../matrice_nf4.json).

Modes
  verifier-donnees    bind sealed train/validation files and encode them; no model, no GPU.
  figer-versions      write the dependency lock from the installed environment (CUDA host,
                      after an authorised installation); no model, no GPU.
  microqualification  --etape miniature: random tiny Llama saved locally, then real NF4 +
                      LoRA + paged AdamW 8-bit on CUDA, toy data sealed and bound like real data,
                      eight runs (normal; stop before a step; SIGTERM during accumulation; stop
                      just before an update; deadline after an update; SIGTERM during an
                      evaluation; stop file before the last update, to be ignored; NaN gradient),
                      then a reload of the normal run in a fresh process. A real SIGTERM or the
                      global deadline, seen at any point, ends the series with exit 7.
                      --etape base_8b: the base model, a few steps on toy data, module and
                      parameter checks, memory and time per step, reload.
  entrainement        full protocol on sealed data; refuses sizes other than 4250/500/250. With
                      --reprendre-de checkpoint-N, resumes a previous run of the same identity
                      (see « Resumption » below).
  recharger           internal: reload an adapter in a fresh process and compare probe logits.

The base model is either the gated repository at the pinned revision, or with --base a local
copy that base_verifiee.py proves byte-identical to that revision (no token needed).

Data policy (--politique-donnees, verifier-donnees and entrainement): « stricte » by default,
protocole.lier unchanged; « extract_exploratoire_v1 » binds an Extract exploratory sealing with
scellement_extract.lier; « rjdb_substitution_v1 » binds the RJDB substitution sealing with
scellement_rjdb.lier; « mixte_v1 » binds the mixed Vision + RJDB sealing with scellement_mixte.lier;
« quatre_roles_v1 » binds the four-role sealing (Extract, MH, NH, Rerank, contract per CV) with
scellement_quatre_roles.lier; « unifie_6000_v1 » binds the source-aware 6,000-row synthetic seal with
scellement_unifie.lier. Every policy trains on the returned lists and never reopens the paths. One policy per run.
Only the explicit option takes either path; it is written in the manifest and in the run identity.

Refusals happen before any model is loaded, in this order: arguments (5) -> data binding (3)
-> template and encoding (3, 4, 5) -> dependency lock and CUDA (5, 2) -> base copy (5) ->
stop already requested (7) -> training arguments of the installed version (5). With --base,
the tokenizer is read from the copy before the copy is verified; a differing copy is still
refused before any model is loaded.
Each run then ends with one status, written at once to <run>/statut.json:
  termine                  every planned update done, no stop: exit 0 only if every check,
                           the end-of-training validation and the reload conform; 7 if a stop
                           request cut the final validation and nothing else failed; otherwise 6;
  arrete                   stop requested during training (file, SIGTERM, deadline, or the
                           projection guard below): the adapter of the last completed update is
                           saved; validation and reload are not run; exit 7, never a success;
  arrete_avant_chargement  stop requested before the model was loaded: nothing loaded, exit 7;
  refuse_modele            loaded model fails the NF4/LoRA checks: nothing trained, exit 6;
  echec_numerique          a gradient is missing or not finite before an update: that update is
                           not applied, exit 6;
  exception                any other error during training (out of memory...): exit 6.
Stop requests are checked before loading, before each step, after each accumulation
micro-batch, just before each optimizer update (so no update follows a request seen there),
and after each update except the last (a graceful stop: that step is saved, not evaluated).
SIGTERM and the deadline also interrupt an evaluation; a stop file does not. The deadline is global: it
starts with the process and also bounds evaluation and the reload subprocess. A cooperative
check cannot interrupt a blocked kernel: an external controller remains required for the hard
time and cost limit.
Projection guard (entrainement and microqualification base_8b; not the miniature): after
--garde-apres-pas updates (default 10), and again after each later update except the last, the
remaining time is projected from the last --garde-fenetre update durations (default 100): their
median, and a favourable value, that median minus --garde-ecarts-types standard errors (default
2), times the updates left, plus the evaluations still due and a fixed margin (--garde-marge-s)
for saving and the reload. The run stops only when even the favourable projection ends after the
deadline at --garde-confirmations consecutive checks (default 3); it then stops like any stop
after an update (checkpoint saved, exit 7), with the motive « fin_projetee_apres_l_echeance » and
the projection in the manifest. With --plafond-usd and --prix-horaire-usd, the deadline is the
shorter of --echeance-s and the time the cap buys at that price, counted from the start of this
process. Upper bounds (BORNES_GARDE) are refused, so that no setting switches the guard off
silently; in training, the manifest also says whether the guard can act, once the number of
updates is known.
Each update's duration and end time (UTC) are journalled as it ends and recorded in the results,
with the correlation of successive durations (entrainement and microqualification).
Resumption (entrainement): each checkpoint is sealed after it is written (NOM_SCEAU: the run's
identity and the SHA-256 of every file, sub-folders included). --reprendre-de is refused with code 5,
before any output, unless the seal is intact, the required files are present and unchanged, nothing
was added (file or folder), the step agrees, and this
process is the same run: same sealed data, lock, verified base, hyperparameters, arguments and
seed, and same code unless --accepter-version-differente gives a reason (recorded). Transformers
then restores the trainer state, adapter, optimizer, scheduler and random generators; before the
first update the launcher checks the step, the adapter weights, the optimizer states and the
scheduler, and stops with exit 6 if one was not restored. The manifest records the chain of
resumptions. Deadline, cap and guard apply to the resumed process alone: time already spent is
the operator's to deduct from the cap.

The training code path is the same for microqualification and entrainement. It has not been
executed on CUDA yet.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import inspect
import json
import math
import os
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

# Under python -I the script's own directory is not on sys.path; add it explicitly.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import protocole as P  # noqa: E402
import scellement_extract as SE  # noqa: E402
import scellement_rjdb as SR  # noqa: E402
import scellement_mixte as SM  # noqa: E402
import scellement_quatre_roles as SQ  # noqa: E402
import scellement_unifie as SU  # noqa: E402
import scellement_fusion as SF  # noqa: E402

# Data policy: « stricte » is protocole.lier, unchanged; the Extract exploratory path
# (scellement_extract.lier) and the RJDB substitution path (scellement_rjdb.lier) are taken only when
# asked for explicitly, and are written in the manifest and, for those paths only, in the run's identity.
POLITIQUE_STRICTE_NOM = "stricte"
POLITIQUES_DONNEES = (POLITIQUE_STRICTE_NOM, SE.POLITIQUE, SR.POLITIQUE, SM.POLITIQUE, SQ.POLITIQUE, SU.POLITIQUE, SF.POLITIQUE)
LIAISONS = {SE.POLITIQUE: SE.lier, SR.POLITIQUE: SR.lier, SM.POLITIQUE: SM.lier, SQ.POLITIQUE: SQ.lier, SU.POLITIQUE: SU.lier, SF.POLITIQUE: SF.lier}

TOLERANCE_RECHARGEMENT = 1e-3     # max |logit difference| / max |logit|, declared before any run
MINI = {"hidden_size": 256, "intermediate_size": 512, "num_hidden_layers": 2, "num_attention_heads": 4,
        "num_key_value_heads": 2}
TAILLES_MINI = {"train": 32, "validation": 8, "test": 8}
SIGNAL = {"recu": False}
STATUTS_ARRET = ("arrete", "arrete_avant_chargement")


def _sigterm(*_):
    SIGNAL["recu"] = True


class ArretDemande(Exception):
    """Stop requested before an optimizer update or during an evaluation; raised from a callback."""


class EchecNumerique(Exception):
    """Gradient missing or not finite just before an optimizer update."""


class RepriseIncomplete(Exception):
    """A resumed run whose step, weights, optimizer or scheduler were not restored from its
    checkpoint; raised before its first update, recorded as an exception (exit 6)."""


class Echeance:
    """Global deadline on the monotonic clock."""

    def __init__(self, secondes: float):
        if not (isinstance(secondes, (int, float)) and math.isfinite(secondes) and secondes > 0):
            raise P.Refus(P.REFUS_ENVIRONNEMENT, "echeance_invalide", secondes)
        self.fin = time.monotonic() + secondes

    @classmethod
    def jusqu_a(cls, fin: float) -> "Echeance":
        """A deadline ending at a given monotonic time, already validated by its parent."""
        e = cls.__new__(cls)
        e.fin = fin
        return e

    def restant(self) -> float:
        return self.fin - time.monotonic()


def positif_fini(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0


def echeance_retenue(echeance_s, plafond_usd=None, prix_horaire_usd=None) -> dict:
    """Global deadline in seconds: --echeance-s, or the time --plafond-usd buys at
    --prix-horaire-usd when that is shorter. Pure function. The cap is what this process may
    spend from its own start: time already spent on the pod is the operator's to deduct."""
    if not positif_fini(echeance_s):
        raise P.Refus(P.REFUS_ENVIRONNEMENT, "echeance_invalide", echeance_s)
    for nom, valeur in (("plafond_usd", plafond_usd), ("prix_horaire_usd", prix_horaire_usd)):
        if valeur is not None and not positif_fini(valeur):
            raise P.Refus(P.REFUS_ENVIRONNEMENT, f"{nom}_invalide", valeur)
    if plafond_usd is not None and prix_horaire_usd is None:
        raise P.Refus(P.REFUS_ENVIRONNEMENT, "plafond_sans_prix_horaire", plafond_usd)
    d = {"echeance_s": echeance_s, "plafond_usd": plafond_usd, "prix_horaire_usd": prix_horaire_usd,
         "echeance_du_plafond_s": None, "secondes": echeance_s, "origine": "echeance_s"}
    if plafond_usd is not None:
        d["echeance_du_plafond_s"] = plafond_usd / prix_horaire_usd * 3600
        if d["echeance_du_plafond_s"] < echeance_s:
            d.update(secondes=d["echeance_du_plafond_s"], origine="plafond_usd")
    return d


def reglage_garde(args) -> dict:
    """The projection guard's settings from the command line, refused (code 5) before any folder
    is created when out of range: below the minimum, or above BORNES_GARDE, where the guard would
    in practice be off without saying so (review of 86461e6b, n°4)."""
    r = {"apres_pas": args.garde_apres_pas, "fenetre": args.garde_fenetre, "ecarts_types": args.garde_ecarts_types,
         "confirmations": args.garde_confirmations, "facteur_evaluation": args.garde_facteur_evaluation,
         "marge_fixe_s": args.garde_marge_s}
    for nom in ("apres_pas", "fenetre", "confirmations"):
        if r[nom] < 1:
            raise P.Refus(P.REFUS_ENVIRONNEMENT, f"garde_{nom}_invalide", r[nom])
    if not positif_fini(r["facteur_evaluation"]):
        raise P.Refus(P.REFUS_ENVIRONNEMENT, "garde_facteur_evaluation_invalide", r["facteur_evaluation"])
    for nom in ("ecarts_types", "marge_fixe_s"):
        if not (fini(r[nom]) and r[nom] >= 0):
            raise P.Refus(P.REFUS_ENVIRONNEMENT, f"garde_{nom}_invalide", r[nom])
    for nom, maximum in BORNES_GARDE.items():
        if r[nom] > maximum:
            raise P.Refus(P.REFUS_ENVIRONNEMENT, f"garde_{nom}_hors_bornes", {"valeur": r[nom], "maximum": maximum})
    return r


def journal(sortie: Path, evenement: dict) -> None:
    with (sortie / "journal.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **evenement}, ensure_ascii=False, default=str) + "\n")
        f.flush()
        os.fsync(f.fileno())


def ecrire_json(chemin: Path, objet) -> None:
    chemin.write_text(json.dumps(objet, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def code_sha256() -> dict:
    import base_verifiee
    return {**P.outils_sha256(), "lanceur/lancer_qlora_nf4.py": P.sha256_fichier(Path(__file__)),
            "lanceur/base_verifiee.py": P.sha256_fichier(Path(__file__).with_name("base_verifiee.py")),
            "lanceur/scellement_extract.py": P.sha256_fichier(Path(__file__).with_name("scellement_extract.py")),
            "lanceur/scellement_rjdb.py": P.sha256_fichier(Path(__file__).with_name("scellement_rjdb.py")),
            "lanceur/scellement_mixte.py": P.sha256_fichier(Path(__file__).with_name("scellement_mixte.py")),
            "lanceur/scellement_quatre_roles.py": P.sha256_fichier(Path(__file__).with_name("scellement_quatre_roles.py")),
            "lanceur/scellement_unifie.py": P.sha256_fichier(Path(__file__).with_name("scellement_unifie.py")),
            "reference_de_la_base": P.sha256_fichier(base_verifiee.REFERENCE)}


def fini(x) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)


# --- Run identity and resumption (pure apart from reading files) ------------------------------
# A training checkpoint is sealed right after transformers writes it (Sceau callback): the run's
# identity and the SHA-256 of every file of the checkpoint, in NOM_SCEAU. --reprendre-de accepts a
# checkpoint only if its seal is intact, its files are those sealed, its step is the one recorded,
# and this process is the same run: same sealed data and binding, lock, verified base,
# hyperparameters, arguments and seed, and same code unless --accepter-version-differente gives a
# reason, recorded. Deadline, cap and projection guard are this process's own.
NOM_SCEAU = "identite_run.json"
# Without any of these, transformers 5.22.1 silently skips that part of the restore
# (trainer.py: _load_optimizer_and_scheduler, _load_rng_state), so they are required here.
FICHIERS_POINT_REQUIS = ("adapter_model.safetensors", "adapter_config.json", "optimizer.pt", "scheduler.pt",
                         "rng_state.pth", "trainer_state.json")
SECTIONS_IDENTITE = ("donnees_sha256", "verrou_sha256", "base", "hyperparametres", "arguments", "version")


def sha256_flux(chemin: Path) -> str:
    """SHA-256 read in 8 MiB blocks: checkpoint files reach hundreds of MB."""
    h = hashlib.sha256()
    with Path(chemin).open("rb") as f:
        for bloc in iter(lambda: f.read(8 << 20), b""):
            h.update(bloc)
    return h.hexdigest()


def empreinte_identite(identite: dict) -> str:
    return P.sha256_octets(json.dumps(identite, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode())


def horodatage_utc(t: float) -> str:
    return datetime.datetime.fromtimestamp(t, datetime.timezone.utc).isoformat(timespec="milliseconds")


def donnees_des_fichiers(chemins: dict) -> dict:
    """The five bound files, hashed directly: what a resumption checks before any output exists."""
    return {"train": sha256_flux(chemins["train"]), "validation": sha256_flux(chemins["validation"]),
            "audit": sha256_flux(chemins["audit"]), "empreintes_test": sha256_flux(chemins["empreintes"]),
            "scellement": sha256_flux(chemins["scellement"])}


def donnees_de_la_liaison(liaison: dict) -> dict:
    """The same five hashes, as the binding (P.lier) reports them for the rows actually loaded."""
    return {"train": liaison["fichiers_sha256"]["train"], "validation": liaison["fichiers_sha256"]["validation"],
            "audit": liaison["audit_sha256"], "empreintes_test": liaison["empreintes_test_sha256"],
            "scellement": liaison["scellement_sha256"]}


def identite_run(args, donnees_sha256: dict) -> dict:
    """What makes two processes the same training run. Process limits (deadline, cap, price,
    guard, stop file, output folder) and paths are not part of it; file contents are."""
    import base_verifiee
    arguments = {"masque": args.masque, "longueur_max": args.longueur_max, "troncature": args.troncature,
                 "tailles_libres": bool(args.tailles_libres), "graine": args.graine}
    politique = getattr(args, "politique_donnees", POLITIQUE_STRICTE_NOM)
    if politique != POLITIQUE_STRICTE_NOM:        # the strict identity stays what it was
        arguments["politique_donnees"] = politique
    return {"donnees_sha256": donnees_sha256,
            "verrou_sha256": sha256_flux(args.verrou),
            "base": {"depot": P.BASE, "revision": P.REVISION, "reference_sha256": sha256_flux(base_verifiee.REFERENCE),
                     "source": "copie_verifiee" if args.base else "depot"},
            "hyperparametres": {**HYPERPARAMETRES, "echauffement": ECHAUFFEMENT, "lora": LORA,
                                "pas_eval": 100, "pas_sauvegarde": 100},
            "arguments": arguments,
            "version": code_sha256()}


def ecarts_identite(attendue: dict, actuelle: dict) -> dict:
    """Sections that differ, with both values; {} when the two identities are the same run."""
    return {k: {"point_de_controle": attendue.get(k), "ce_run": actuelle.get(k)}
            for k in SECTIONS_IDENTITE if attendue.get(k) != actuelle.get(k)}


def entrees_du_point(dossier: Path) -> tuple[list, list]:
    """(files, folders) under a checkpoint, as paths relative to it, recursively, without following
    links (a link is listed as a file); the seal itself is left out."""
    fichiers, dossiers = [], []
    for racine, sous, noms in os.walk(dossier, followlinks=False):
        rel = Path(racine).relative_to(dossier)
        for nom in sous:
            (fichiers if (Path(racine) / nom).is_symlink() else dossiers).append((rel / nom).as_posix())
        fichiers += [(rel / nom).as_posix() for nom in noms if (rel / nom).as_posix() != NOM_SCEAU]
    return sorted(fichiers), sorted(dossiers)


def sceller_point_de_controle(dossier: Path, identite: dict, chaine: list, pas: int, pas_total: int) -> dict:
    """Write NOM_SCEAU into a checkpoint transformers has just saved; returns the seal. Every file is
    sealed, sub-folders included (relative path), so that the resumption gate can refuse anything
    added afterwards."""
    fichiers = {nom: sha256_flux(Path(dossier) / nom) for nom in entrees_du_point(Path(dossier))[0]}
    sceau = {"identite": identite, "identite_sha256": empreinte_identite(identite), "pas": pas, "pas_total": pas_total,
             "fichiers_sha256": fichiers, "chaine_reprises": chaine, "ecrit_utc": horodatage_utc(time.time())}
    ecrire_json(Path(dossier) / NOM_SCEAU, sceau)
    return sceau


def verifier_reprise(args) -> dict:
    """--reprendre-de: every check that needs no model, before any output is created. Raises
    P.Refus (code 5) at the first failure; returns the resumption record for the manifest."""
    point = Path(args.reprendre_de)

    def refus(motif, details=None):
        raise P.Refus(P.REFUS_ENVIRONNEMENT, motif, {"point_de_controle": str(point), **(details or {})})
    if not point.is_dir() or not point.name.startswith("checkpoint-") or not point.name[len("checkpoint-"):].isdigit():
        refus("point_de_controle_introuvable")
    pas_nom = int(point.name[len("checkpoint-"):])
    try:
        sceau = json.loads((point / NOM_SCEAU).read_text(encoding="utf-8"))
        etat = json.loads((point / "trainer_state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        refus("point_de_controle_non_scelle_ou_illisible", {"erreur": f"{type(exc).__name__}: {exc}"})
    if not isinstance(sceau, dict) or empreinte_identite(sceau.get("identite")) != sceau.get("identite_sha256"):
        refus("sceau_altere")
    manquants = [n for n in FICHIERS_POINT_REQUIS if not (point / n).is_file()]
    if manquants:
        refus("fichiers_de_reprise_manquants", {"manquants": manquants})
    non_scelles = [n for n in FICHIERS_POINT_REQUIS if n not in sceau.get("fichiers_sha256", {})]
    if non_scelles:
        refus("fichiers_de_reprise_non_scelles", {"non_scelles": non_scelles})
    # Review of bef78c68, N1: anything added after sealing is refused, file or folder. transformers
    # 5.22.1 would load a model.safetensors found there first, non-strictly, or adapters placed in
    # sub-folders (trainer.py, _load_from_checkpoint).
    fichiers, dossiers = entrees_du_point(point)
    scelles = set(sceau["fichiers_sha256"])
    parents = {p.as_posix() for n in scelles for p in Path(n).parents if p.as_posix() != "."}
    etrangeres = sorted((set(fichiers) - scelles) | (set(dossiers) - parents))
    if etrangeres:
        refus("entrees_non_scellees", {"entrees": etrangeres})
    differents = [n for n, h in sceau["fichiers_sha256"].items() if not (point / n).is_file() or sha256_flux(point / n) != h]
    if differents:
        refus("fichiers_differents_du_sceau", {"fichiers": differents})
    if not (etat.get("global_step") == sceau.get("pas") == pas_nom):
        refus("pas_incoherent", {"nom": pas_nom, "sceau": sceau.get("pas"), "etat": etat.get("global_step")})
    if not isinstance(etat.get("max_steps"), int) or pas_nom >= etat["max_steps"]:
        refus("point_de_controle_deja_final", {"pas": pas_nom, "pas_total": etat.get("max_steps")})
    try:
        actuelle = identite_run(args, donnees_des_fichiers(chemins_donnees(args)))
    except OSError as exc:
        refus("identite_de_ce_run_illisible", {"erreur": f"{type(exc).__name__}: {exc}"})
    ecarts = ecarts_identite(sceau["identite"], actuelle)
    accord = (args.accepter_version_differente or "").strip() or None
    if ecarts and not (set(ecarts) == {"version"} and accord):
        refus("reprise_d_un_autre_run" if set(ecarts) - {"version"} else "version_du_lanceur_differente",
              {"ecarts": ecarts, "accord_version_requis": set(ecarts) == {"version"}})
    segment = {"de": str(point.resolve()), "pas": pas_nom, "pas_total": etat["max_steps"],
               "sceau_sha256": sha256_flux(point / NOM_SCEAU), "identite_sha256": sceau["identite_sha256"],
               "lanceur_sha256": actuelle["version"]["lanceur/lancer_qlora_nf4.py"],
               "accord_version": ({"motif": accord, "ecarts": ecarts} if ecarts else None),
               "debut_utc": horodatage_utc(time.time())}
    return {"point_de_controle": str(point.resolve()), "pas": pas_nom, "pas_total": etat["max_steps"],
            "identite_attendue": sceau["identite"], "accord_version": segment["accord_version"],
            "chaine": list(sceau.get("chaine_reprises") or []) + [segment]}


def autocorrelation(valeurs: list, decalage: int = 1) -> float | None:
    """Correlation between update durations « decalage » apart (review of 86461e6b, n°1: the guard
    assumes independent durations). None with fewer than decalage + 2 values or no spread."""
    if len(valeurs) < decalage + 2:
        return None
    m = sum(valeurs) / len(valeurs)
    denominateur = sum((x - m) ** 2 for x in valeurs)
    if denominateur == 0:
        return None
    return sum((valeurs[i] - m) * (valeurs[i + decalage] - m) for i in range(len(valeurs) - decalage)) / denominateur


# --- Checks before any model ------------------------------------------------------------------

def charger_tokenizer(source: str, revision: str | None, remplacer: bool):
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    from transformers import AutoTokenizer
    local = Path(source).is_dir()
    tok = AutoTokenizer.from_pretrained(source, local_files_only=True) if local else \
        AutoTokenizer.from_pretrained(source, revision=revision)
    info = P.verifier_gabarit(tok, remplacer)
    fichiers = {f.name: P.sha256_fichier(f) for f in sorted(Path(source).glob("tokenizer*.json"))} if local else None
    return tok, {**info, "source": source, "revision": None if local else revision, "fichiers_sha256": fichiers,
                 "vocabulaire": len(tok), "eot_id": tok.convert_tokens_to_ids(P.EOT), "bos_id": tok.bos_token_id}


def etape_donnees(chemins: dict, charger_tok, masque: str, longueur_max: int, troncature: str, tailles: dict | None,
                  politique: str = POLITIQUE_STRICTE_NOM):
    """Bind first (local, no network), then load the tokenizer, then encode the very lists
    returned by the binding; the paths are not reopened. The binding is protocole.lier unless the
    Extract exploratory policy or the RJDB substitution policy is asked for explicitly."""
    if politique not in POLITIQUES_DONNEES:
        raise P.Refus(P.REFUS_DONNEES, "politique_de_donnees_inconnue", politique)
    lier = LIAISONS.get(politique, P.lier)
    tr, va, liaison = lier(chemins["train"], chemins["validation"], chemins["audit"], chemins["empreintes"],
                           chemins["scellement"], tailles)
    tok, info_tok = charger_tok()
    ex_tr, prep_tr = P.preparer(tok, tr, masque, longueur_max, troncature)
    ex_va, prep_va = P.preparer(tok, va, masque, longueur_max, troncature)
    return tok, ex_tr, ex_va, {"liaison": liaison, "tokenizer": info_tok,
                               "preparation": {"train": prep_tr, "validation": prep_va}}


# Variables that change memory or numerics without changing the code or the arguments
# (PYTORCH_CUDA_ALLOC_CONF made the 7 700-token run fit on the qualification GPU). Recorded by value, None when
# absent. Never a copy of os.environ, which on a pod holds the provider API key and maybe HF_TOKEN.
# PYTHON* variables are left out: the launcher runs under -I, which ignores them.
VARIABLES_ENREGISTREES = ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF", "CUDA_VISIBLE_DEVICES",
                          "CUDA_LAUNCH_BLOCKING", "CUBLAS_WORKSPACE_CONFIG", "NVIDIA_TF32_OVERRIDE",
                          "BNB_CUDA_VERSION", "TOKENIZERS_PARALLELISM", "OMP_NUM_THREADS",
                          "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE")


def variables_enregistrees(environ=None) -> dict:
    environ = os.environ if environ is None else environ
    return {**{k: environ.get(k) for k in VARIABLES_ENREGISTREES}, "python_isole": bool(sys.flags.isolated)}


def etape_environnement(verrou_chemin: Path | None) -> dict:
    installees = P.versions_installees()
    verrou = json.loads(Path(verrou_chemin).read_text(encoding="utf-8")) if verrou_chemin else None
    ecarts = P.ecarts_environnement(installees, verrou)
    if ecarts:
        raise P.Refus(P.REFUS_ENVIRONNEMENT, "environnement_non_conforme", ecarts)
    import torch
    from transformers import TrainerCallback
    if not hasattr(TrainerCallback, "on_pre_optimizer_step"):
        raise P.Refus(P.REFUS_ENVIRONNEMENT, "rappel_avant_mise_a_jour_absent_de_cette_version")
    if not torch.cuda.is_available():
        raise P.Refus(P.REFUS_CUDA, "cuda_indisponible")
    if not torch.cuda.is_bf16_supported():
        raise P.Refus(P.REFUS_CUDA, "bf16_non_pris_en_charge_par_ce_gpu")
    gpu = {"nom": torch.cuda.get_device_name(0), "cuda_torch": torch.version.cuda,
           "memoire_octets": torch.cuda.get_device_properties(0).total_memory}
    try:
        gpu["pilote"] = subprocess.run(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                                       capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError) as exc:
        gpu["pilote"] = f"non lu : {type(exc).__name__}"
    return {"versions": installees, "verrou_sha256": P.sha256_fichier(Path(verrou_chemin)), "gpu": gpu,
            "variables": variables_enregistrees()}


def etape_base(dossier: Path | None) -> tuple[str, str | None, dict]:
    """Base source and revision for loading. A local copy must be byte-identical to the pinned
    revision; the gated repository is otherwise loaded at that revision."""
    if dossier is None:
        return P.BASE, P.REVISION, {"source": P.BASE, "revision": P.REVISION}
    import base_verifiee
    rapport = base_verifiee.verifier(Path(dossier))
    if not rapport["identique"]:
        raise P.Refus(P.REFUS_ENVIRONNEMENT, "copie_de_base_differente_de_la_revision", rapport["ecarts"])
    return str(dossier), None, {"source": str(dossier), "identique_a": f"{P.BASE}@{P.REVISION}", "verification": rapport}


# --- Model ------------------------------------------------------------------------------------

def config_bnb():
    import torch
    from transformers import BitsAndBytesConfig
    return BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_use_double_quant=True,
                              bnb_4bit_compute_dtype=torch.bfloat16)


def charger_base(source: str, revision: str | None):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM
    majeur, mineur = (int(x) for x in transformers.__version__.split(".")[:2])
    cle_dtype = "dtype" if (majeur, mineur) >= (4, 56) else "torch_dtype"
    kw = {"quantization_config": config_bnb(), "device_map": {"": 0}, cle_dtype: torch.bfloat16}
    if not Path(source).is_dir():
        kw["revision"] = revision
    return AutoModelForCausalLM.from_pretrained(source, **kw)


def preparer_kbit(model, entrainement: bool):
    """Same preparation in training and at reload, so both probes follow one numeric path
    (prepare_model_for_kbit_training casts the non-quantised parameters to float32)."""
    from peft import prepare_model_for_kbit_training
    return prepare_model_for_kbit_training(model, use_gradient_checkpointing=entrainement,
                                           gradient_checkpointing_kwargs={"use_reentrant": False})


# LoRA and training hyperparameters: one definition, used to build the run and recorded in its
# identity (a resumed run must have the same).
LORA = {"r": 64, "lora_alpha": 128, "lora_dropout": 0.05, "target_modules": list(P.PROJECTIONS), "bias": "none",
        "task_type": "CAUSAL_LM"}
HYPERPARAMETRES = {"num_train_epochs": 3, "per_device_train_batch_size": 2, "per_device_eval_batch_size": 2,
                   "gradient_accumulation_steps": 8, "learning_rate": 2e-4, "lr_scheduler_type": "cosine",
                   "optim": "paged_adamw_8bit", "bf16": True, "gradient_checkpointing": True,
                   "gradient_checkpointing_kwargs": {"use_reentrant": False}, "max_grad_norm": 0.3, "logging_steps": 1,
                   "logging_nan_inf_filter": False, "eval_strategy": "steps", "save_strategy": "steps",
                   "report_to": "none", "remove_unused_columns": False, "dataloader_drop_last": False,
                   "load_best_model_at_end": False}
ECHAUFFEMENT = 0.03


def ajouter_lora(model):
    from peft import LoraConfig, get_peft_model
    return get_peft_model(preparer_kbit(model, True), LoraConfig(**LORA))


def controler_modele(model, cfg: dict) -> dict:
    """Every target projection is an NF4 double-quantised 4-bit layer with bf16 compute; only
    LoRA parameters train, lm_head excluded, and their count equals the analytic formula."""
    import bitsandbytes as bnb
    import torch
    couches = []
    for nom, mod in model.named_modules():
        if nom.rsplit(".", 1)[-1] in P.PROJECTIONS and hasattr(mod, "base_layer"):
            b = mod.base_layer
            qs = getattr(b.weight, "quant_state", None)
            couches.append({"nom": nom, "linear4bit": isinstance(b, bnb.nn.Linear4bit),
                            "quant_type": getattr(b.weight, "quant_type", None),
                            "double_quant": bool(getattr(qs, "nested", False)),
                            "compute_bf16": getattr(b, "compute_dtype", None) == torch.bfloat16})
    entrainables = {n: p.numel() for n, p in model.named_parameters() if p.requires_grad}
    attendu = P.parametres_lora(cfg, 64)
    r = {"couches_ciblees": len(couches), "couches_attendues": cfg["num_hidden_layers"] * len(P.PROJECTIONS),
         "toutes_nf4_double_bf16": all(c["linear4bit"] and c["quant_type"] == "nf4" and c["double_quant"]
                                       and c["compute_bf16"] for c in couches),
         "parametres_entrainables": sum(entrainables.values()), "parametres_attendus": attendu,
         "seulement_lora": all("lora_" in n for n in entrainables),
         "lm_head_non_adapte": not any("lm_head" in n for n in entrainables),
         "exemples_non_conformes": [c for c in couches if not (c["linear4bit"] and c["quant_type"] == "nf4")][:5]}
    r["conforme"] = (r["couches_ciblees"] == r["couches_attendues"] and r["toutes_nf4_double_bf16"]
                     and r["parametres_entrainables"] == attendu and r["seulement_lora"] and r["lm_head_non_adapte"])
    return r


# --- Projection guard (pure) --------------------------------------------------------------------
# Review of 351249c5 (probe s14): deciding on 3 measures, with an upper median, at the first check
# past the deadline, stopped many runs that could finish, and a median of all measures saw a
# slowdown late. The defaults below were compared with the old rule on the same scenarios, by
# garde_projection/comparer_regles.py; the spread of update durations there is a hypothesis, none
# was measured (the qualification data had uniform lengths). Each is a command-line option.
# First decision after 10 updates: with fewer, the median and the spread are too uncertain (with 5,
# more stops of runs that could finish). Waiting costs 10 updates plus the confirmations below: the
# earliest stop comes after update 12, about 58 min at 290 s per update.
GARDE_APRES_PAS = 10
# The estimate uses the last 100 update durations only, so a slowdown weighs fully once half the
# window is slow (about 50 updates), instead of half of all the updates made. The price: a passing
# slowdown longer than that stops a run that could have finished. 50 reacts 25 updates sooner but
# stops more runs that could finish, on noise as on a shorter passing slowdown.
GARDE_FENETRE = 100
# Favourable value: window median minus 2 standard errors. A run stops only if even that value
# overruns, so noise alone rarely stops a run that can finish; the price is a later stop of a run
# that overruns by a few per cent only.
GARDE_ECARTS_TYPES = 2.0
# Three consecutive checks past the deadline, so that one unusual window does not stop the run.
GARDE_CONFIRMATIONS = 3
# One validation row against one training sequence. Measured on the qualification GPU (historique.json of the two
# 8B passes, 4 rows each): 0.21 at ~3 800 tokens, 0.165 at ~7 700. 0.16 is below both, so that this
# estimate never pushes towards a stop (0.21 stops a run that has 1 % to spare). It only serves until
# the first evaluation: the longest evaluation actually measured then replaces it.
FACTEUR_EVALUATION = 0.16
# Final save, status files and the reload in a fresh process: 27 and 28 s for the 8B on the qualification GPU, from
# the end of training to the end of the process. Intermediate checkpoint saves fall outside the update
# durations too: about 2 s for the one of the 3-update qualification pass (train_runtime minus 3 medians and the
# evaluation; inferred, not measured directly). 120 s leaves about three times what those suggest.
MARGE_FIXE_S = 120.0
REGLAGE_GARDE = {"apres_pas": GARDE_APRES_PAS, "fenetre": GARDE_FENETRE, "ecarts_types": GARDE_ECARTS_TYPES,
                 "confirmations": GARDE_CONFIRMATIONS, "facteur_evaluation": FACTEUR_EVALUATION,
                 "marge_fixe_s": MARGE_FIXE_S}
# Upper bounds, refused above (review of 86461e6b, n°4: 1e9 standard errors or a first check after
# 1 000 000 updates switched the guard off without a word):
#   apres_pas 100: one evaluation period; the first check then still leaves 87 % of a 798-update run;
#   fenetre 1000: beyond the 795 to 798 updates of the protocol, the window is the whole run anyway;
#   ecarts_types 5: at 3 already, a 2 % shortfall is seen only after about 12 h (sensitivity table);
#   confirmations 20: about 1.6 h of consecutive checks at 290 s per update;
#   facteur_evaluation 1: a validation row (one forward pass) costs less than a training sequence
#     (forward, recomputed forward, backward): 0.165 and 0.21 measured on the qualification GPU;
#   marge_fixe_s 3600: 28 s measured for the final save and the reload.
BORNES_GARDE = {"apres_pas": 100, "fenetre": 1000, "ecarts_types": 5.0, "confirmations": 20,
                "facteur_evaluation": 1.0, "marge_fixe_s": 3600.0}
SEQUENCES_PAR_MISE_A_JOUR = 2 * 8      # per_device_train_batch_size x gradient_accumulation_steps
MOTIF_PROJECTION = "fin_projetee_apres_l_echeance"
# Normal-theory constants: interquartile range / 1.349 estimates a standard deviation; the standard
# error of a median is sqrt(pi / 2) = 1.2533 times that of a mean.
IQR_EN_ECART_TYPE = 1.349
ERREUR_TYPE_MEDIANE = 1.2533


def quantile(triees: list, q: float) -> float:
    """Linear interpolation between the order statistics of a sorted, non-empty list (the
    « inclusive » method of statistics.quantiles)."""
    x = q * (len(triees) - 1)
    i = math.floor(x)
    if i + 1 >= len(triees):
        return triees[-1]
    return triees[i] + (x - i) * (triees[i + 1] - triees[i])


def mediane(valeurs) -> float | None:
    """The median: the mean of the two middle values when the count is even."""
    v = sorted(valeurs)
    return quantile(v, 0.5) if v else None


def estimation_par_mise_a_jour(durees: list, fenetre: int, ecarts_types: float) -> dict:
    """Seconds per update from the last « fenetre » durations (chronological order): their median,
    and a favourable value, that median minus « ecarts_types » standard errors of a median (the
    standard deviation estimated from the interquartile range), never below the fastest update of
    the window."""
    recentes = sorted(durees[-fenetre:])
    med = quantile(recentes, 0.5)
    dispersion = (quantile(recentes, 0.75) - quantile(recentes, 0.25)) / IQR_EN_ECART_TYPE
    erreur_type = ERREUR_TYPE_MEDIANE * dispersion / math.sqrt(len(recentes))
    return {"fenetre": len(recentes), "seconde_par_pas_mediane": med, "dispersion_s": dispersion,
            "erreur_type_s": erreur_type, "seconde_par_pas_favorable": max(med - ecarts_types * erreur_type, recentes[0])}


def evaluations_restantes(pas_faits: int, pas_total: int, pas_eval: int) -> int:
    """Evaluations still due after update « pas_faits » if training goes on: transformers 5.22.1
    evaluates after every update numbered a multiple of eval_steps, the current one included (its
    evaluation follows on_step_end), and after the last one when that is not a multiple
    (DefaultFlowCallback)."""
    multiples = pas_total // pas_eval - (pas_faits - 1) // pas_eval
    return multiples + (1 if pas_total % pas_eval else 0)


def projection_fin(durees: list, pas_faits: int, pas_total: int, evaluations_mesurees: list, maintenant: float,
                   fin_echeance: float, garde: dict) -> dict:
    """Projected time to the end of the run, against the deadline. Pure function: the clock
    readings are arguments. « durees » are the update durations in chronological order; they
    exclude evaluations and saves, counted apart. « garde »: the REGLAGE_GARDE keys plus pas_eval
    and exemples_validation. The decision (« depasse_l_echeance ») uses the favourable value."""
    e = estimation_par_mise_a_jour(durees, garde["fenetre"], garde["ecarts_types"])
    if evaluations_mesurees:
        s_eval, source = max(evaluations_mesurees), "mesuree"
    else:
        s_eval, source = (garde["exemples_validation"] * e["seconde_par_pas_mediane"] / SEQUENCES_PAR_MISE_A_JOUR
                          * garde["facteur_evaluation"]), "estimee"
    restantes = pas_total - pas_faits
    n_eval = evaluations_restantes(pas_faits, pas_total, garde["pas_eval"])
    hors_mises_a_jour = n_eval * s_eval + garde["marge_fixe_s"]
    favorable = e["seconde_par_pas_favorable"] * restantes + hors_mises_a_jour
    return {"pas_faits": pas_faits, "pas_total": pas_total, "mises_a_jour_mesurees": len(durees), **e,
            "mises_a_jour_restantes": restantes, "evaluations_restantes": n_eval, "seconde_par_evaluation": s_eval,
            "source_evaluation": source, "marge_fixe_s": garde["marge_fixe_s"],
            "duree_restante_projetee_s": e["seconde_par_pas_mediane"] * restantes + hors_mises_a_jour,
            "duree_restante_favorable_s": favorable, "temps_restant_avant_echeance_s": fin_echeance - maintenant,
            "depasse_l_echeance": maintenant + favorable > fin_echeance}


class GardeProjection:
    """The guard's state across updates. Pure (no torch; the clock readings are arguments), so that
    the control callback and garde_projection/comparer_regles.py run the same code."""

    def __init__(self, garde: dict):
        self.garde = garde
        self.consecutifs, self.depassements_vus, self.verifications = 0, 0, 0
        self.premiere, self.derniere = None, None

    def verifier(self, durees: list, pas_faits: int, pas_total: int, evaluations_mesurees: list, maintenant: float,
                 fin_echeance: float) -> dict | None:
        """After an update other than the last, its duration already in « durees »: the projection
        when the guard stops the run; None before « apres_pas » measured updates, or while fewer
        than « confirmations » consecutive checks end after the deadline."""
        if len(durees) < self.garde["apres_pas"]:
            return None
        p = projection_fin(durees, pas_faits, pas_total, evaluations_mesurees, maintenant, fin_echeance, self.garde)
        self.verifications += 1
        self.consecutifs = self.consecutifs + 1 if p["depasse_l_echeance"] else 0
        self.depassements_vus += 1 if p["depasse_l_echeance"] else 0
        p["depassements_consecutifs"] = self.consecutifs
        if self.premiere is None:
            self.premiere = p
        self.derniere = p
        return p if self.consecutifs >= self.garde["confirmations"] else None


def explication_projection(p: dict) -> str:
    return (f"fin projetée dans {p['duree_restante_projetee_s'] / 3600:.2f} h ({p['mises_a_jour_restantes']} mises à jour "
            f"restantes à {p['seconde_par_pas_mediane']:.1f} s, médiane des {p['fenetre']} dernières ; "
            f"{p['evaluations_restantes']} évaluations à {p['seconde_par_evaluation']:.0f} s, {p['source_evaluation']} ; "
            f"marge {p['marge_fixe_s']:.0f} s). Même avec une estimation favorable de "
            f"{p['seconde_par_pas_favorable']:.1f} s par mise à jour, la fin tomberait dans "
            f"{p['duree_restante_favorable_s'] / 3600:.2f} h, alors que l'échéance tombe dans "
            f"{p['temps_restant_avant_echeance_s'] / 3600:.2f} h, et ce pour la {p['depassements_consecutifs']}e "
            f"vérification de suite : arrêt propre avant d'engager cette dépense")


# --- Training -----------------------------------------------------------------------------------

def arguments(sortie: Path, graine: int, max_steps: int | None, pas_eval: int, pas_sauvegarde: int):
    from transformers import TrainingArguments
    params = inspect.signature(TrainingArguments).parameters
    # Deep copy of the nested dict, so that TrainingArguments never shares it with HYPERPARAMETRES.
    kw = {**json.loads(json.dumps(HYPERPARAMETRES)), "output_dir": str(sortie / "points"), "eval_steps": pas_eval,
          "save_steps": pas_sauvegarde, "seed": graine, "data_seed": graine}
    if max_steps:
        kw["max_steps"] = max_steps
    # 3 % warm-up: warmup_ratio where it exists; transformers 5.x reads warmup_steps < 1 as a ratio.
    if "warmup_ratio" in params:
        kw["warmup_ratio"], mode = ECHAUFFEMENT, "warmup_ratio"
    elif TrainingArguments.get_warmup_steps(SimpleNamespace(warmup_steps=ECHAUFFEMENT), 100) == 3:
        kw["warmup_steps"], mode = ECHAUFFEMENT, "warmup_steps_fraction"
    else:
        raise P.Refus(P.REFUS_ENVIRONNEMENT, "echauffement_non_exprimable_dans_cette_version")
    inconnus = [k for k in kw if k not in params]
    if inconnus:
        raise P.Refus(P.REFUS_ENVIRONNEMENT, "arguments_inconnus_de_cette_version", inconnus)
    return TrainingArguments(**kw), mode


def rappels(sortie: Path | None, fichier_arret: Path | None, echeance: Echeance, declencheur: tuple | None,
            garde: dict | None = None, scellement: dict | None = None, reprise: dict | None = None):
    """Control callback (stops, numeric guard, applied learning rate, duration of each update,
    projection guard when « garde » = the REGLAGE_GARDE keys plus pas_eval and
    exemples_validation, restore checks when « reprise » = {point_de_controle, pas}); with
    « scellement » = {identite, chaine}, a callback that seals each checkpoint; and for the
    microqualification only a trigger placed after them, so it acts after the control's own check
    of the same event. A trigger is (event, completed updates, action[, micro-batch number])."""
    import torch
    from transformers import TrainerCallback

    class Controle(TrainerCallback):
        def __init__(self):
            self.arret, self.lr_appliques, self.gradients_verifies, self.durees = None, [], 0, []
            self.debut_pas = None
            self.suivi = GardeProjection(garde) if garde else None
            self.mises_a_jour, self.reprise_verifiee = [], None

        def on_train_begin(self, args, state, control, model=None, optimizer=None, lr_scheduler=None, **kw):
            """Resumed run: transformers has restored the state, the adapter, the optimizer and the
            scheduler (trainer.py: _init_training_state, train, _prepare_for_training); check each
            before the first update, and stop at once if one was not restored."""
            if not reprise:
                return
            n = reprise["pas"]
            entrainables = [p for p in model.parameters() if p.requires_grad]
            # accelerate wraps the optimizer (AcceleratedOptimizer.optimizer); transformers 5.22.1
            # creates the scheduler after that and does not wrap it, unwrapped here all the same.
            etats = getattr(optimizer, "optimizer", optimizer).state
            ordonnanceur = getattr(lr_scheduler, "scheduler", lr_scheduler)
            from safetensors.torch import load_file
            sauves = load_file(str(Path(reprise["point_de_controle"]) / "adapter_model.safetensors"))
            somme_fichier = sum(float(t.double().abs().sum()) for t in sauves.values())
            somme_modele = sum(float(p.detach().double().abs().sum()) for p in entrainables)
            self.reprise_verifiee = {
                "pas_restaure": state.global_step == n,
                "poids_restaures": len(sauves) == len(entrainables) > 0
                and abs(somme_fichier - somme_modele) <= 1e-6 * max(1.0, somme_fichier),
                "etats_optimiseur_restaures": len(entrainables) > 0 and all(etats.get(p) for p in entrainables),
                "ordonnanceur_restaure": getattr(ordonnanceur, "last_epoch", None) == n,
                "details": {"pas_etat": state.global_step, "pas_attendu": n, "tenseurs_fichier": len(sauves),
                            "parametres_entrainables": len(entrainables), "somme_abs_fichier": somme_fichier,
                            "somme_abs_modele": somme_modele, "pas_ordonnanceur": getattr(ordonnanceur, "last_epoch", None)}}
            if sortie is not None:
                journal(sortie, {"evenement": "reprise_verifiee", **self.reprise_verifiee})
            manques = [k for k, v in self.reprise_verifiee.items() if v is False]
            if manques:
                raise RepriseIncomplete(f"non restauré depuis {reprise['point_de_controle']} : {', '.join(manques)}")

        def _motif(self):
            return P.motif_arret(fichier_arret, echeance.fin, time.monotonic(), SIGNAL["recu"])

        def _noter(self, motif, pas, moment, **details):
            self.arret = {"motif": motif, "pas": pas, "moment": moment, **details}
            if sortie is not None:
                journal(sortie, {"evenement": "arret", **self.arret})

        def _projeter(self, state):
            """Projection guard, once the update just made is counted: (motive, details) when the
            guard stops the run, (None, {}) otherwise (see GardeProjection.verifier)."""
            if self.suivi is None:
                return None, {}
            deja = self.suivi.premiere is not None
            mesurees = [h["eval_runtime"] for h in getattr(state, "log_history", []) if "eval_runtime" in h]
            p = self.suivi.verifier(self.durees, state.global_step, state.max_steps, mesurees, time.monotonic(),
                                    echeance.fin)
            if not deja and self.suivi.premiere is not None and sortie is not None:
                journal(sortie, {"evenement": "projection", **self.suivi.premiere})
            if p:
                return MOTIF_PROJECTION, {"projection": p, "explication": explication_projection(p)}
            return None, {}

        def _arreter_si_demande(self, state, moment):
            motif = self._motif()
            if motif:
                self._noter(motif, state.global_step, moment)
                raise ArretDemande(motif)

        def on_step_begin(self, args, state, control, **kw):
            self.debut_pas = time.monotonic()
            self._arreter_si_demande(state, "avant_le_pas")

        def on_substep_end(self, args, state, control, **kw):
            self._arreter_si_demande(state, "pendant_l_accumulation")

        def on_pre_optimizer_step(self, args, state, control, model=None, optimizer=None, **kw):
            self._arreter_si_demande(state, "avant_la_mise_a_jour")
            entrainables = [p for p in model.parameters() if p.requires_grad]
            grads = [p.grad for p in entrainables if p.grad is not None]
            if not entrainables or len(grads) != len(entrainables):
                raise EchecNumerique(f"gradients manquants : {len(entrainables) - len(grads)} sur {len(entrainables)}")
            if not bool(torch.stack([torch.isfinite(g).all() for g in grads]).all()):
                raise EchecNumerique(f"gradient non fini avant la mise à jour {state.global_step + 1}")
            taux = {float(g["lr"]) for g in optimizer.param_groups}
            if len(taux) != 1:
                raise EchecNumerique(f"taux différents selon les groupes : {sorted(taux)}")
            self.gradients_verifies += 1
            self.lr_appliques.append({"pas_completes": state.global_step, "lr": taux.pop()})

        def on_step_end(self, args, state, control, **kw):
            if self.debut_pas is not None:
                # Each update's duration and end time, journalled as it happens (a killed pod keeps
                # them), so that the correlation of successive durations is measured on a real run.
                self.durees.append(time.monotonic() - self.debut_pas)
                maj = {"pas": state.global_step, "duree_s": self.durees[-1], "fin_utc": horodatage_utc(time.time())}
                self.mises_a_jour.append(maj)
                if sortie is not None:
                    journal(sortie, {"evenement": "mise_a_jour", **maj})
            # After the last update there is nothing left to spare: a request seen now must not
            # downgrade a complete run (its validation remains bounded by on_prediction_step).
            if state.global_step >= state.max_steps:
                return control
            motif, details = self._motif(), {}
            if not motif and self.arret is None:
                motif, details = self._projeter(state)
            if motif and self.arret is None:
                self._noter(motif, state.global_step, "apres_la_mise_a_jour", **details)
                control.should_training_stop = True
                control.should_save = True
                control.should_evaluate = False      # stopping: save this step, skip its evaluation
            return control

        def on_prediction_step(self, args, state, control, **kw):
            # Only the hard limits interrupt an evaluation; a stop file is a graceful request,
            # honoured at the next step, so the evaluation and save of this step complete.
            # Each hard limit is tested on its own: a stop file must not mask them.
            motif = P.motif_arret(None, echeance.fin, time.monotonic(), SIGNAL["recu"])
            if motif:
                if self.arret is None:
                    self._noter(motif, state.global_step, "pendant_l_evaluation")
                raise ArretDemande(motif)

    controle = Controle()
    callbacks = [controle]
    if scellement:
        class Sceau(TrainerCallback):
            """After transformers has written checkpoint-N (on_save follows _save_checkpoint), seal it."""
            def on_save(self, args, state, control, **kw):
                t0 = time.monotonic()
                dossier = Path(args.output_dir) / f"checkpoint-{state.global_step}"
                sceau = sceller_point_de_controle(dossier, scellement["identite"], scellement["chaine"],
                                                  state.global_step, state.max_steps)
                if sortie is not None:
                    journal(sortie, {"evenement": "point_de_controle_scelle", "pas": state.global_step,
                                     "fichiers": len(sceau["fichiers_sha256"]), "duree_s": time.monotonic() - t0})
        callbacks.append(Sceau())
    if not declencheur:
        return controle, callbacks

    class Declencheur(TrainerCallback):
        """Microqualification only: provokes one event at a given point."""
        def __init__(self):
            self.fait, self.sous_pas = False, 0

        def _agir(self, evenement, state, model=None):
            ev, pas, action = declencheur[:3]
            rang = declencheur[3] if len(declencheur) > 3 else None
            if self.fait or evenement != ev or state.global_step != pas:
                return
            if rang is not None and self.sous_pas != rang:
                return
            self.fait = True
            if action == "fichier":
                Path(fichier_arret).touch()
            elif action == "sigterm":
                os.kill(os.getpid(), signal.SIGTERM)
            elif action == "echeance":
                echeance.fin = time.monotonic() - 1.0
            elif action == "nan":
                next(p for p in model.parameters() if p.requires_grad and p.grad is not None).grad.fill_(float("nan"))

        def on_step_begin(self, args, state, control, **kw):
            self.sous_pas = 0

        def on_step_end(self, args, state, control, **kw):
            self._agir("on_step_end", state)

        def on_substep_end(self, args, state, control, model=None, **kw):
            self.sous_pas += 1
            self._agir("on_substep_end", state, model)

        def on_pre_optimizer_step(self, args, state, control, model=None, **kw):
            self._agir("on_pre_optimizer_step", state, model)

        def on_prediction_step(self, args, state, control, **kw):
            self._agir("on_prediction_step", state)

    return controle, callbacks + [Declencheur()]


def sonde(model, ids: list[int]):
    """Probe logits under an explicit bf16 autocast, in training and at reload alike: after
    training, accelerate already wraps the forward in a bf16 autocast (trainer.py:2203-2206), so
    the same explicit context makes the reload follow the same numeric path."""
    import torch
    model.train(False)
    with torch.no_grad(), torch.autocast(device_type=model.device.type, dtype=torch.bfloat16):
        logits = model(input_ids=torch.tensor([ids[:64]], device=model.device)).logits.float().cpu()
    return logits


def decrire_optimiseur(opt) -> dict | None:
    """What the optimizer actually is, not its class name: transformers 5.22.1 builds
    paged_adamw_8bit as bitsandbytes.optim.AdamW(optim_bits=8, is_paged=True)
    (trainer_optimizer.py:256-289), not as the PagedAdamW8bit class (observed on the training pod).
    bitsandbytes gives uint8 states only to parameters of at least args.min_8bit_size elements,
    32-bit states below: each such parameter is checked for both Adam states (state1, state2).
    Read through attributes only, so that the tests can pass a simulated optimizer."""
    if opt is None:
        return None
    args = getattr(opt, "args", None)
    seuil = getattr(args, "min_8bit_size", None)
    etats = getattr(opt, "state", {})

    def uint8(p, cle) -> bool:
        return str(getattr(etats.get(p, {}).get(cle), "dtype", None)) == "torch.uint8"

    grands = [p for g in getattr(opt, "param_groups", []) for p in g["params"]
              if type(seuil) is int and p.numel() >= seuil]
    return {"classe": f"{type(opt).__module__}.{type(opt).__name__}", "pagine": getattr(opt, "is_paged", None),
            "bits": getattr(args, "optim_bits", None),
            "etats": sorted({str(v.dtype) for st in etats.values() for k, v in st.items()
                             if k in ("state1", "state2") and hasattr(v, "dtype")}),
            "seuil_8_bits": seuil, "parametres_8_bits_attendus": len(grands),
            "parametres_sans_etats_uint8": sum(1 for p in grands if not (uint8(p, "state1") and uint8(p, "state2")))}


def optimiseur_conforme(o) -> bool:
    """Paged AdamW 8-bit as built by bitsandbytes: paged, 8-bit, and both states in uint8 for
    every parameter large enough to get them, with at least one such parameter (so never
    before the first update, when no state exists yet)."""
    # bitsandbytes.optim.adamw holds both AdamW and PagedAdamW8bit.
    return (isinstance(o, dict) and str(o.get("classe", "")).startswith("bitsandbytes.optim.adamw.")
            and o.get("pagine") is True and o.get("bits") == 8
            and type(o.get("parametres_8_bits_attendus")) is int and o["parametres_8_bits_attendus"] > 0
            and type(o.get("parametres_sans_etats_uint8")) is int and o["parametres_sans_etats_uint8"] == 0)


def bilan(r: dict, max_steps_impose: int | None) -> dict:
    """Checks on what actually ran, then whether the run is complete. Pure function.
    A check that does not apply to the status is None, not True."""
    attendus = (max_steps_impose,) if max_steps_impose else tuple(3 * x for x in r["mises_a_jour_par_epoque_attendues"])
    pertes, normes, evals = r["pertes_brutes"], r["normes_gradient"], r["evaluations"]
    termine = r["statut"] == "termine"
    v = {
        "modele_nf4_lora": r["modele"]["conforme"],
        "optimiseur_paged_adamw_8bit": optimiseur_conforme(r["optimiseur"]),
        "taux_applique_conforme": r["ecarts_lr"] == [],
        # A resumed run checks the updates of this process only, from its starting step on.
        "gradients_verifies_avant_chaque_mise_a_jour": r["gradients_verifies"] == r["pas_realises"] - r.get("pas_depart", 0) > 0,
        "reprise_restauree": (all((r["reprise"].get("verifications") or {}).get(k) is True for k in
                                  ("pas_restaure", "poids_restaures", "etats_optimiseur_restaures", "ordonnanceur_restaure"))
                              if r.get("reprise") else None),
        "pertes_brutes_finies": len(pertes) > 0 and all(fini(x) for x in pertes),
        "normes_gradient_finies": len(normes) > 0 and all(fini(x) for x in normes),
        "evaluations_intermediaires_finies": all(fini(x) for x in evals),
        "validation_finale_finie": fini((r.get("validation_finale") or {}).get("eval_loss")) if termine else None,
        "poids_finis": r["poids_finis"] is True,
        "pas_totaux_conformes": r["max_steps"] in attendus,
    }
    conforme_execution = all(x for x in v.values() if x is not None)
    return {"verifications": v, "conforme_execution": conforme_execution, "acheve": termine,
            "conforme": termine and conforme_execution}


def entrainer(sortie: Path, base_source: str, revision: str | None, tok, ex_tr, ex_va, graine: int,
              echeance: Echeance, max_steps: int | None = None, pas_eval: int = 100, pas_sauvegarde: int = 100,
              declencheur: tuple | None = None, fichier_arret: Path | None = None,
              garde: dict | None = None, scellement: dict | None = None, reprise: dict | None = None) -> dict:
    """One run. Always returns a dict with « statut », also written to <sortie>/statut.json as
    soon as it is known; never raises for a stop, a refused model, a numeric failure or another
    training error. With « garde » (the REGLAGE_GARDE keys), the projection guard is on (see the
    module docstring); with « scellement » = {identite, chaine}, each checkpoint is sealed; with
    « reprise » (from verifier_reprise), training resumes from that checkpoint, whose restore is
    checked before the first update."""
    import torch
    from transformers import Trainer, set_seed
    sortie.mkdir(parents=True, exist_ok=False)

    def noter_statut(r):
        ecrire_json(sortie / "statut.json", {k: r.get(k) for k in ("statut", "arret", "pas_realises", "max_steps",
                                                                     "echec_numerique", "exception", "adaptateur", "conforme")})

    motif = P.motif_arret(fichier_arret, echeance.fin, time.monotonic(), SIGNAL["recu"])
    if motif:
        r = {"statut": "arrete_avant_chargement", "arret": {"motif": motif, "pas": 0, "moment": "avant_le_chargement"},
             "conforme": False}
        journal(sortie, {"evenement": "arret", **r["arret"]})
        noter_statut(r)
        return r
    args, mode_echauffement = arguments(sortie, graine, max_steps, pas_eval, pas_sauvegarde)
    garde = {**garde, "pas_eval": pas_eval, "exemples_validation": len(ex_va)} if garde else None
    controle, callbacks = rappels(sortie, fichier_arret, echeance, declencheur, garde, scellement, reprise)
    set_seed(graine)
    model = ajouter_lora(charger_base(base_source, revision))
    modele = controler_modele(model, model.config.to_dict())
    journal(sortie, {"evenement": "modele", **modele})
    if not modele["conforme"]:
        del model
        torch.cuda.empty_cache()
        r = {"statut": "refuse_modele", "modele": modele, "conforme": False}
        noter_statut(r)
        return r
    pad = tok.convert_tokens_to_ids(P.EOT)

    def collateur(lot):
        a = P.assembler(lot, pad)
        return {k: torch.tensor(v, dtype=torch.long) for k, v in a.items()}

    kw = {"processing_class": tok} if "processing_class" in inspect.signature(Trainer).parameters else {}
    trainer = Trainer(model=model, args=args, train_dataset=ex_tr, eval_dataset=ex_va, data_collator=collateur,
                      callbacks=callbacks, **kw)
    torch.cuda.reset_peak_memory_stats()
    t0, echec, exception = time.monotonic(), None, None
    try:
        # Resumed: transformers restores the adapter, optimizer, scheduler, random generators and
        # trainer state (completed steps, log history), and skips the batches already used in the
        # current epoch; the control callback checks the first four before the first update.
        trainer.train(resume_from_checkpoint=str(reprise["point_de_controle"]) if reprise else None)
    except ArretDemande:
        pass                                   # recorded in controle.arret
    except EchecNumerique as exc:
        echec = str(exc)
        journal(sortie, {"evenement": "echec_numerique", "motif": echec})
    except Exception as exc:                   # noqa: BLE001 - recorded as a status, never hidden
        exception = {"type": type(exc).__name__, "message": str(exc)[:1000], "pile": traceback.format_exc()[-3000:]}
        journal(sortie, {"evenement": "exception", "type": exception["type"]})
    duree = time.monotonic() - t0
    model.zero_grad(set_to_none=True)          # gradients of an update never applied
    etat = trainer.state
    # A request seen during the evaluation that follows the last update leaves the run complete
    # (statut termine) without validation; code_de_sortie then reports a stop (7) if nothing else
    # failed (validation_seule_interrompue).
    arret_en_cours = controle.arret is not None and not (
        controle.arret["moment"] == "pendant_l_evaluation" and etat.global_step == etat.max_steps)
    statut = ("exception" if exception else "echec_numerique" if echec else "arrete" if arret_en_cours
              else "termine" if etat.global_step == etat.max_steps else "incomplet")
    opt = getattr(trainer.optimizer, "optimizer", trainer.optimizer)
    echauff = args.get_warmup_steps(etat.max_steps)
    r = {"statut": statut, "echec_numerique": echec, "exception": exception, "arret": controle.arret, "modele": modele,
         "mode_echauffement": mode_echauffement, "max_steps": etat.max_steps, "pas_realises": etat.global_step,
         "pas_echauffement": echauff, "mises_a_jour_par_epoque_attendues": P.mises_a_jour_par_epoque(len(ex_tr), 2, 8),
         "optimiseur": decrire_optimiseur(opt),
         "groupes_optimiseur": [{k: v for k, v in g.items() if k != "params"} for g in opt.param_groups] if opt else [],
         "gradients_verifies": controle.gradients_verifies, "lr_appliques": controle.lr_appliques,
         "ecarts_lr": P.ecarts_lr(controle.lr_appliques, etat.max_steps, echauff, 2e-4),
         "pertes_brutes": [h["loss"] for h in etat.log_history if "loss" in h],
         "normes_gradient": [h["grad_norm"] for h in etat.log_history if "grad_norm" in h],
         "evaluations": [h["eval_loss"] for h in etat.log_history if "eval_loss" in h],
         "poids_finis": all(bool(torch.isfinite(p).all()) for p in model.parameters() if p.requires_grad),
         "points_de_controle": sorted(p.name for p in (sortie / "points").glob("checkpoint-*")),
         "duree_s": duree, "seconde_par_pas_mediane": mediane(controle.durees),
         "pas_depart": reprise["pas"] if reprise else 0,
         "reprise": ({"point_de_controle": reprise["point_de_controle"], "pas": reprise["pas"],
                      "verifications": controle.reprise_verifiee} if reprise else None),
         "durees_mises_a_jour": controle.mises_a_jour,
         "autocorrelation_durees": {"decalage_1": autocorrelation(controle.durees, 1),
                                    "decalage_1_sans_la_premiere": autocorrelation(controle.durees[1:], 1),
                                    "mises_a_jour": len(controle.durees)},
         "garde_projection": ({**garde, "verifications": controle.suivi.verifications,
                               "depassements_vus": controle.suivi.depassements_vus,
                               "premiere": controle.suivi.premiere, "derniere": controle.suivi.derniere}
                              if garde else None),
         "pic_memoire_octets": torch.cuda.max_memory_allocated()}
    if statut in ("termine", "arrete"):
        final = sortie / ("adaptateur_final" if statut == "termine" else "adaptateur_arret")
        trainer.save_model(str(final))
        r["adaptateur"] = str(final)
        r["adaptateur_sha256"] = {f.name: P.sha256_fichier(f) for f in sorted(final.glob("*.safetensors"))}
    noter_statut(r)
    if statut == "termine":
        # Validation of the retained adapter: the evaluation transformers runs at the last step
        # (DefaultFlowCallback), read from the log, never rerun; validation split only, never test.
        fin = [h for h in etat.log_history if "eval_loss" in h and h.get("step") == etat.global_step]
        r["validation_finale"] = ({"source": "evaluation_du_dernier_pas", "pas": etat.global_step, **fin[-1]} if fin
                                  else {"source": "absente", "motif": (controle.arret or {}).get("motif")})
        if echeance.restant() > 0:
            from safetensors.torch import save_file
            ids = ex_va[0]["input_ids"]
            save_file({"logits": sonde(model, ids), "input_ids": torch.tensor(ids[:64])}, str(sortie / "sonde.safetensors"))
    elif statut == "arrete":
        r["validation_finale"] = {"source": "non_effectuee", "motif": "arrêt demandé : validation et rechargement non effectués"}
    ecrire_json(sortie / "historique.json", etat.log_history)
    if statut not in ("exception",):
        r.update(bilan(r, max_steps))
    else:
        r["conforme"] = False
    noter_statut(r)
    journal(sortie, {"evenement": "fin", "statut": statut, "conforme": r["conforme"]})
    del trainer, model
    torch.cuda.empty_cache()
    return r


def adaptateurs_identiques(a: Path, b: Path) -> bool:
    from safetensors.torch import load_file
    import torch
    ta, tb = load_file(str(a / "adapter_model.safetensors")), load_file(str(b / "adapter_model.safetensors"))
    return ta.keys() == tb.keys() and all(torch.equal(ta[k], tb[k]) for k in ta)


def recharger_dans_un_nouveau_processus(sortie: Path, base_source: str, revision: str | None, adaptateur: str,
                                        echeance: Echeance) -> dict:
    """« coupe »: True when the reload did not run to its own end (deadline, killed by a signal),
    so that an interruption is not mistaken for a measured defect; a crash is not a cut."""
    if echeance.restant() <= 0:
        return {"conforme": False, "motif": "echeance_globale_atteinte", "coupe": True}
    if not (sortie / "sonde.safetensors").is_file():
        return {"conforme": False, "motif": "sonde_absente", "coupe": False}
    cmd = [sys.executable, "-I", "-B", str(Path(__file__).resolve()), "recharger", "--base", base_source,
           "--adaptateur", adaptateur, "--sonde", str(sortie / "sonde.safetensors")]
    if revision:
        cmd += ["--revision", revision]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=max(1.0, echeance.restant()))
    except subprocess.TimeoutExpired:
        return {"conforme": False, "motif": "echeance_globale_pendant_le_rechargement", "coupe": True}
    try:
        verdict = json.loads(p.stdout.strip().splitlines()[-1])
    except (ValueError, IndexError):
        # Nothing readable: killed by a signal (negative code) is a cut; a crash with its own
        # non-negative code (traceback, out of memory) is a defect the subprocess observed.
        return {"conforme": False, "code": p.returncode, "erreur": p.stderr[-2000:], "coupe": p.returncode < 0}
    return {**verdict, "code": p.returncode, "coupe": p.returncode < 0}


def mode_recharger(args) -> int:
    import torch
    from peft import PeftModel
    from safetensors.torch import load_file
    ref = load_file(args.sonde)
    model = PeftModel.from_pretrained(preparer_kbit(charger_base(args.base, args.revision), False), args.adaptateur)
    obtenu = sonde(model, ref["input_ids"].tolist())
    ecart = float((obtenu - ref["logits"]).abs().max() / ref["logits"].abs().max().clamp_min(1e-12))
    conforme = bool(torch.isfinite(obtenu).all()) and ecart <= TOLERANCE_RECHARGEMENT
    print(json.dumps({"ecart_relatif_max": ecart, "tolerance": TOLERANCE_RECHARGEMENT, "conforme": conforme}))
    return P.OK if conforme else P.ECHEC_QUALIFICATION


# --- Decisions (pure) -------------------------------------------------------------------------

def validation_seule_interrompue(r: dict) -> bool:
    """A complete run whose only missing check is the final validation, cut short by a stop
    request: an interruption, not an observed defect."""
    echecs = [k for k, v in (r.get("verifications") or {}).items() if v is False]
    return (r.get("statut") == "termine" and (r.get("arret") or {}).get("moment") == "pendant_l_evaluation"
            and echecs == ["validation_finale_finie"])


def code_de_sortie(r: dict) -> int:
    """0 only for a complete, conforming run whose reload also conforms; 7 for a stop before or
    during training, or during the final validation when nothing else failed; 6 otherwise."""
    if r.get("statut") == "termine" and r.get("conforme") and (r.get("rechargement") or {}).get("conforme"):
        return P.OK
    if r.get("statut") in STATUTS_ARRET or validation_seule_interrompue(r):
        return P.ARRETE
    return P.ECHEC_QUALIFICATION


ESSAIS_MINIATURE = {
    # name: (trigger (event, completed updates, action[, micro-batch]), expected outcome).
    # 32 toy rows, batch 2, accumulation 8: 2 updates per epoch, 6 in all; micro-batches 1 to 7
    # of an update end with on_substep_end, the 8th goes to the optimizer step.
    "normal": (None, {"statut": "termine"}),
    "arret_fichier_avant_le_pas": (("on_step_end", 2, "fichier"),
                                   {"statut": "arrete", "motif": "fichier_arret", "pas": 2, "moments": ("avant_le_pas",)}),
    "arret_sigterm_pendant_l_accumulation": (("on_substep_end", 2, "sigterm", 1),
                                             {"statut": "arrete", "motif": "sigterm", "pas": 2,
                                              "moments": ("pendant_l_accumulation",)}),
    "arret_fichier_avant_la_mise_a_jour": (("on_substep_end", 2, "fichier", 7),
                                           {"statut": "arrete", "motif": "fichier_arret", "pas": 2,
                                            "moments": ("avant_la_mise_a_jour",)}),
    "arret_echeance_apres_la_mise_a_jour": (("on_pre_optimizer_step", 1, "echeance"),
                                            {"statut": "arrete", "motif": "echeance", "pas": 2,
                                             "moments": ("apres_la_mise_a_jour",)}),
    # 8 validation rows, eval batch 2: 4 evaluation batches; the trigger acts at the first,
    # the control sees it at the second.
    "arret_sigterm_pendant_l_evaluation": (("on_prediction_step", 2, "sigterm"),
                                           {"statut": "arrete", "motif": "sigterm", "pas": 2,
                                            "moments": ("pendant_l_evaluation",)}),
    # A stop file posted just before the last update: that update runs, the request is then
    # ignored (nothing left to spare) and the run must remain complete and conforming.
    "arret_fichier_au_dernier_pas_ignore": (("on_pre_optimizer_step", 5, "fichier"), {"statut": "termine"}),
    "garde_numerique": (("on_substep_end", 1, "nan", 1), {"statut": "echec_numerique", "pas": 1}),
}
MOMENTS_AVANT_MISE_A_JOUR = ("avant_le_pas", "pendant_l_accumulation", "avant_la_mise_a_jour")


def attente_remplie(r: dict, attendu: dict, sans_mise_a_jour_apres_demande: bool | None) -> bool:
    """Whether one microqualification run did what its scenario expects. Pure function."""
    if r.get("statut") != attendu["statut"]:
        return False
    if attendu["statut"] == "termine":
        return bool(r.get("conforme"))
    if attendu["statut"] == "echec_numerique":
        return r.get("pas_realises") == attendu["pas"] and r.get("poids_finis") is True
    a = r.get("arret") or {}
    ok = (r.get("conforme_execution") is True and a.get("motif") == attendu["motif"]
          and a.get("pas") == attendu["pas"] and a.get("moment") in attendu["moments"]
          and r.get("pas_realises") == attendu["pas"])
    point = f"checkpoint-{attendu['pas']}" in r.get("points_de_controle", [])
    if a.get("moment") in MOMENTS_AVANT_MISE_A_JOUR:
        ok = ok and point and sans_mise_a_jour_apres_demande is True
    elif a.get("moment") == "apres_la_mise_a_jour":
        ok = ok and point
    # « pendant_l_evaluation »: the save of that step follows its evaluation, so no checkpoint
    # exists for it; no update can happen during an evaluation.
    return ok


# --- Modes ------------------------------------------------------------------------------------

def chemins_donnees(args) -> dict:
    return {"train": args.train, "validation": args.validation, "audit": args.scellement_dir / "audit.json",
            "empreintes": args.scellement_dir / "empreintes_test.json", "scellement": args.scellement_dir / "scellement.json"}


def jouet_scelle(dossier: Path, tailles: dict, graine: int, mots_cv: int) -> dict:
    """Toy splits written and sealed exactly as the custodian would; the launcher then binds them."""
    dossier.mkdir(parents=True, exist_ok=True)
    lignes = P.donnees_jouet(tailles, graine, mots_cv)
    for nom, l in lignes.items():
        P.ecrire_jsonl(dossier / f"{nom}.jsonl", l)
    P.sceller(dossier / "train.jsonl", dossier / "validation.jsonl", dossier / "test.jsonl", dossier / "scelle")
    return {"train": dossier / "train.jsonl", "validation": dossier / "validation.jsonl",
            "audit": dossier / "scelle/audit.json", "empreintes": dossier / "scelle/empreintes_test.json",
            "scellement": dossier / "scelle/scellement.json"}


def creer_miniature(dossier: Path, tok, graine: int) -> None:
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(graine)
    cfg = LlamaConfig(**MINI, vocab_size=len(tok), max_position_embeddings=8192, rope_theta=500000.0,
                      rms_norm_eps=1e-5, tie_word_embeddings=False, bos_token_id=tok.bos_token_id,
                      eos_token_id=tok.convert_tokens_to_ids(P.EOT))
    LlamaForCausalLM(cfg).to(torch.bfloat16).save_pretrained(str(dossier))


def boucle_miniature(sortie: Path, base: str, tok, ex_tr, ex_va, graine: int, echeance: Echeance) -> tuple[dict, dict, str | None]:
    """The six scenarios, then the reload. Returns (results, expectations, interruption motive)."""
    resultats, attentes = {}, {}
    for nom, (decl, attendu) in ESSAIS_MINIATURE.items():
        # Each scenario gets its own deadline, bounded by the global one, so that a provoked
        # expiry does not end the following scenarios; a real expiry ends them all.
        if echeance.restant() <= 0:
            return resultats, attentes, "echeance"
        locale = Echeance.jusqu_a(echeance.fin)
        r = entrainer(sortie / nom, base, None, tok, ex_tr, ex_va, graine, locale,
                      pas_eval=2, pas_sauvegarde=2, declencheur=decl, fichier_arret=sortie / f"{nom}.stop")
        provoque = bool(decl) and decl[2] == "sigterm"
        # A real SIGTERM or the real global deadline (a provoked expiry only moves the local
        # one) ends the series without judging the scenario it cut.
        if SIGNAL["recu"] and not provoque:
            resultats[nom] = r
            return resultats, attentes, "sigterm"
        if echeance.restant() <= 0:
            resultats[nom] = r
            return resultats, attentes, "echeance"
        if provoque:
            SIGNAL["recu"] = False             # only the provoked SIGTERM is reset, after its own run
        sans_maj = None
        if r.get("statut") == "arrete" and (r.get("arret") or {}).get("moment") in MOMENTS_AVANT_MISE_A_JOUR:
            point = sortie / nom / "points" / f"checkpoint-{r['arret']['pas']}"
            sans_maj = point.is_dir() and adaptateurs_identiques(point, Path(r["adaptateur"]))
        r["sans_mise_a_jour_apres_demande"] = sans_maj
        resultats[nom] = r
        attentes[nom] = attente_remplie(r, attendu, sans_maj)
    if (motif := interruption_reelle(echeance)):
        return resultats, attentes, motif
    if resultats["normal"].get("statut") == "termine":
        resultats["rechargement"] = recharger_dans_un_nouveau_processus(
            sortie / "normal", base, None, resultats["normal"]["adaptateur"], echeance)
    rechargement = resultats.get("rechargement")
    interruption = interruption_apres_rechargement(rechargement)
    attentes["rechargement"] = attente_rechargement(rechargement, interruption)
    return resultats, attentes, interruption


def rechargement_coupe(rechargement: dict | None) -> bool:
    return rechargement is None or rechargement.get("coupe") is True


def attente_rechargement(rechargement: dict | None, interruption: str | None) -> bool | None:
    """True or False when the reload ran to its own verdict, even if a stop request arrived
    meanwhile (a measured gap stays a defect); None only when a stop request cut it short."""
    if interruption and rechargement_coupe(rechargement):
        return None
    return bool((rechargement or {}).get("conforme"))


def interruption_reelle(echeance: Echeance) -> str | None:
    """A real SIGTERM or the global deadline, checked after the runs and before any reload."""
    if SIGNAL["recu"]:
        return "sigterm"
    if echeance.restant() <= 0:
        return "echeance"
    return None


def interruption_apres_rechargement(rechargement: dict | None) -> str | None:
    """After a reload, in every mode: a SIGTERM is a stop; the deadline is one only if it cut or
    prevented the reload, not if it passes after a reload that completed."""
    if SIGNAL["recu"]:
        return "sigterm"
    if str((rechargement or {}).get("motif", "")).startswith("echeance"):
        return "echeance"
    return None


def code_microqualification(attentes: dict, interruption: str | None) -> int:
    """An expectation observed as failed is a failure (6) even if a stop request follows; with no
    failure, a stop is a stop (7), never a success; 0 only if every expectation was observed
    and met. Expectations are True, False, or None when a stop prevented their check."""
    if any(v is False for v in attentes.values()):
        return P.ECHEC_QUALIFICATION
    if interruption:
        return P.ARRETE
    return P.OK if attentes and all(v is True for v in attentes.values()) else P.ECHEC_QUALIFICATION


def mode_microqualification(args, manifeste: dict) -> int:
    sortie, echeance = args.sortie, args.echeance
    tailles = TAILLES_MINI if args.etape == "miniature" else {"train": 16 * args.pas, "validation": 4, "test": 4}
    chemins = jouet_scelle(sortie / "donnees_jouet", tailles, args.graine, 40 if args.etape == "miniature" else args.mots_cv)
    tok, ex_tr, ex_va, donnees = etape_donnees(
        chemins, lambda: charger_tokenizer(args.tokenizer, P.REVISION, args.remplacer_gabarit),
        args.masque, args.longueur_max, args.troncature, None)
    manifeste["donnees"] = donnees
    manifeste["environnement"] = etape_environnement(args.verrou)
    interruption = None
    if args.etape == "miniature":
        ecrire_json(sortie / "manifeste.json", manifeste)
        base = str(sortie / "base_miniature")
        creer_miniature(Path(base), tok, args.graine)
        resultats, attentes, interruption = boucle_miniature(sortie, base, tok, ex_tr, ex_va, args.graine, echeance)
    else:
        base, revision, info_base = etape_base(args.base)
        manifeste["base"] = info_base
        ecrire_json(sortie / "manifeste.json", manifeste)
        r = entrainer(sortie / "base_8b", base, revision, tok, ex_tr, ex_va, args.graine, echeance,
                      max_steps=args.pas, pas_eval=args.pas, pas_sauvegarde=args.pas, fichier_arret=sortie / "arret.stop",
                      garde=args.garde)
        if r.get("statut") in STATUTS_ARRET:
            interruption = (r.get("arret") or {}).get("motif", "arret")
        if r.get("statut") == "termine":
            pas = P.mises_a_jour_par_epoque(4250, 2, 8)
            r["extrapolation"] = {
                "longueur_essai_jetons": donnees["preparation"]["train"]["jetons"],
                "pas_protocole": [3 * x for x in pas],
                "heures": [round(3 * x * r["seconde_par_pas_mediane"] / 3600, 2) for x in pas],
                "avertissement": "extrapolation à la longueur d'essai ; la longueur réelle des exemples d'origine est inconnue"}
            if args.prix_horaire_usd:
                r["extrapolation"]["cout_usd"] = [round(h * args.prix_horaire_usd, 2) for h in r["extrapolation"]["heures"]]
        interruption = interruption or interruption_reelle(echeance)
        # Reload only a complete, conforming run, and never after a stop request (an 8B reload
        # takes minutes).
        if r.get("statut") == "termine" and r.get("conforme") and not interruption:
            r["rechargement"] = recharger_dans_un_nouveau_processus(sortie / "base_8b", base, revision, r["adaptateur"], echeance)
            interruption = interruption_apres_rechargement(r["rechargement"])
        resultats = {"base_8b": r}
        run_ok = (r.get("statut") == "termine" and bool(r.get("conforme"))
                  and r["modele"]["parametres_entrainables"] == P.VALEURS["parametres_lora_8b"][1])
        if r.get("statut") in STATUTS_ARRET or validation_seule_interrompue(r):
            attentes = {"base_8b": None}                     # stopped: nothing to judge
            interruption = interruption or (r.get("arret") or {}).get("motif", "arret")
        elif not run_ok:
            attentes = {"base_8b": False}
        else:
            attentes = {"base_8b": attente_rechargement(r.get("rechargement"), interruption)}
    code = code_microqualification(attentes, interruption)
    manifeste.update({"resultats": resultats, "attentes": attentes, "interruption": interruption,
                      "statut": "arrete" if interruption else "termine", "conforme": code == P.OK, "code_sortie": code})
    ecrire_json(sortie / "manifeste.json", manifeste)
    print(json.dumps({"conforme": manifeste["conforme"], "code_sortie": code, "interruption": interruption,
                      "attentes": attentes}))
    return code


def mode_entrainement(args, manifeste: dict) -> int:
    politique = getattr(args, "politique_donnees", POLITIQUE_STRICTE_NOM)
    if politique == SF.POLITIQUE:
        if args.tailles_libres:
            raise P.Refus(P.REFUS_DONNEES,'tailles_libres_interdites_pour_fusion',None)
        config,_=SF._load_config(SF.CONFIG_PATH)
        tailles={s:sum(sum(roles.values()) for roles in sources.values()) for s,sources in config['expected_counts'].items()}
    elif politique == SU.POLITIQUE:
        if args.tailles_libres:
            raise P.Refus(P.REFUS_DONNEES, "tailles_libres_interdites_pour_unifie_6000", None)
        tailles = SU.TAILLES
    else:
        tailles = None if args.tailles_libres else P.TAILLES_PROTOCOLE
    source_tok = str(args.base) if args.base else P.BASE
    tok, ex_tr, ex_va, donnees = etape_donnees(
        chemins_donnees(args), lambda: charger_tokenizer(source_tok, P.REVISION, remplacer=False),
        args.masque, args.longueur_max, args.troncature, tailles, politique)
    manifeste["politique_donnees"] = getattr(args, "politique_donnees", POLITIQUE_STRICTE_NOM)
    exclus = {k: v["exclus"] for k, v in donnees["preparation"].items()}
    manifeste.update({"donnees": donnees, "ecart_perimetre": {"tailles_libres": bool(args.tailles_libres),
                                                              "exemples_exclus": exclus,
                                                              "ecart": bool(args.tailles_libres) or any(exclus.values())}})
    # The run's identity, from the rows actually bound; sealed into each checkpoint. A resumption
    # was checked on the files before any output existed: the binding must agree with it.
    identite = identite_run(args, donnees_de_la_liaison(donnees["liaison"]))
    reprise = getattr(args, "reprise", None)
    if reprise:
        ecarts = ecarts_identite(reprise["identite_attendue"], identite)
        if ecarts and not (set(ecarts) == {"version"} and reprise["accord_version"]):
            raise P.Refus(P.REFUS_ENVIRONNEMENT, "donnees_changees_depuis_la_verification_de_la_reprise", ecarts)
    manifeste["identite_run"] = {"identite": identite, "identite_sha256": empreinte_identite(identite)}
    manifeste["reprise"] = {k: v for k, v in reprise.items() if k != "identite_attendue"} if reprise else None
    garde_manifeste = manifeste.get("garde_projection")
    if garde_manifeste and garde_manifeste.get("active"):
        # Now that the number of updates is known (review of 86461e6b, n°4): can the guard act?
        prevues = 3 * P.mises_a_jour_par_epoque(len(ex_tr), 2, 8)[0]
        depart = reprise["pas"] if reprise else 0
        premier = depart + garde_manifeste["premier_arret_possible_apres_la_mise_a_jour"]
        garde_manifeste.update(mises_a_jour_prevues_au_moins=prevues, premier_arret_possible_au_pas=premier,
                               peut_agir=premier < prevues)
        if not garde_manifeste["peut_agir"]:
            garde_manifeste["avertissement"] = (
                f"la garde de projection ne peut pas agir : son premier arrêt possible suit la mise à jour {premier}, "
                f"alors que le run n'en compte que {prevues} au moins, et la dernière n'est jamais arrêtée")
            print(f"AVERTISSEMENT {garde_manifeste['avertissement']}", file=sys.stderr)
    manifeste["environnement"] = etape_environnement(args.verrou)
    base, revision, manifeste["base"] = etape_base(args.base)
    ecrire_json(args.sortie / "manifeste.json", manifeste)
    r = entrainer(args.sortie / "entrainement", base, revision, tok, ex_tr, ex_va, args.graine, args.echeance,
                  fichier_arret=args.fichier_arret, garde=args.garde,
                  scellement={"identite": identite, "chaine": reprise["chaine"] if reprise else []}, reprise=reprise)
    manifeste.update({"resultats": r, "statut": r.get("statut"), "motif_arret": (r.get("arret") or {}).get("motif"),
                      "conforme": False, "code_sortie": "en_attente"})
    ecrire_json(args.sortie / "manifeste.json", manifeste)          # written before the reload
    interruption = "sigterm" if SIGNAL["recu"] else None
    if r.get("statut") == "termine" and r.get("conforme") and not interruption:
        r["rechargement"] = recharger_dans_un_nouveau_processus(args.sortie / "entrainement", base, revision,
                                                                 r["adaptateur"], args.echeance)
        interruption = interruption_apres_rechargement(r["rechargement"])
    elif r.get("statut") == "termine" and r.get("conforme"):
        r["rechargement"] = {"conforme": False, "motif": "non effectué : arrêt demandé avant le rechargement", "coupe": True}
    else:
        r["rechargement"] = {"conforme": False, "motif": f"non effectué : statut {r.get('statut')}, conforme {r.get('conforme')}",
                             "coupe": False}
    code = code_de_sortie(r)
    # Same rule in every mode: a complete, conforming run interrupted before or during its
    # reload is a stop (7); a reload that ran to its own verdict keeps it (a measured gap stays
    # a failure, 6); a deadline passing after a completed reload is no stop.
    attente = attente_rechargement(r["rechargement"], interruption)
    if interruption and r.get("statut") == "termine" and r.get("conforme") and attente is not False:
        code = P.ARRETE
    manifeste.update({"resultats": r, "conforme": code == P.OK, "code_sortie": code, "interruption_finale": interruption})
    ecrire_json(args.sortie / "manifeste.json", manifeste)
    return code


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sous = p.add_subparsers(dest="mode", required=True)

    def communs(sp, donnees_reelles: bool):
        sp.add_argument("--sortie", required=True, type=Path)
        sp.add_argument("--masque", required=True, choices=("assistant", "complet"),
                        help="jetons supervisés : réponse seule ou séquence complète ; aucun défaut (matrice O10)")
        sp.add_argument("--longueur-max", required=True, type=int, help="au plus 8192 ; aucun défaut (matrice O9)")
        sp.add_argument("--troncature", choices=("refuser", "exclure"), default="refuser",
                        help="jamais de troncature silencieuse ; exclure liste chaque exemple écarté")
        if donnees_reelles:
            sp.add_argument("--train", required=True, type=Path)
            sp.add_argument("--validation", required=True, type=Path)
            sp.add_argument("--scellement-dir", required=True, type=Path, help="audit.json, empreintes_test.json, scellement.json")
            sp.add_argument("--politique-donnees", choices=POLITIQUES_DONNEES, default=POLITIQUE_STRICTE_NOM,
                            help=f"liaison des données : « {POLITIQUE_STRICTE_NOM} » (protocole.lier, par défaut, inchangée), "
                                 f"« {SE.POLITIQUE} » (scellement_extract.lier, voie Extract exploratoire), "
                                 f"« {SR.POLITIQUE} » (scellement_rjdb.lier, substitution RJDB), "
                                 f"« {SM.POLITIQUE} » (scellement_mixte.lier, Vision + RJDB) ou "
                                 f"« {SQ.POLITIQUE} » (scellement_quatre_roles.lier, quatre rôles, contrat par CV), ou "
                                 f"« {SU.POLITIQUE} » (scellement_unifie.lier, corpus synthétique à deux sources, 6 000 lignes) ; une seule par run, à demander "
                                 "explicitement ; inscrite au manifeste et à l'identité du run")

    v = sous.add_parser("verifier-donnees")
    communs(v, True)
    v.add_argument("--tokenizer", required=True, help="dossier local ou identifiant du dépôt de base")
    v.add_argument("--remplacer-gabarit", action="store_true", help="copie locale : imposer le gabarit public fixé")
    f = sous.add_parser("figer-versions")
    f.add_argument("--sortie", required=True, type=Path)
    for nom in ("microqualification", "entrainement"):
        sp = sous.add_parser(nom)
        communs(sp, nom == "entrainement")
        sp.add_argument("--verrou", required=True, type=Path)
        sp.add_argument("--graine", required=True, type=int, help="aucune graine d'origine connue (matrice A4)")
        sp.add_argument("--echeance-s", required=True, type=float,
                        help="durée maximale du processus entier, évaluation et rechargement compris ; "
                             "nombre fini > 0 ; un arrêt externe reste requis")
        sp.add_argument("--base", type=Path, help="copie locale de la base, vérifiée identique à la révision fixée")
        sp.add_argument("--garde-apres-pas", type=int, default=GARDE_APRES_PAS,
                        help="garde de projection : première vérification après ce nombre de mises à jour, puis "
                             "après chacune sauf la dernière ; arrêt propre (code 7) quand la fin projetée, même "
                             "favorable, dépasse l'échéance à --garde-confirmations vérifications de suite ; "
                             f"entier >= 1 ; défaut {GARDE_APRES_PAS} ; sans effet sur la miniature")
        sp.add_argument("--garde-fenetre", type=int, default=GARDE_FENETRE,
                        help=f"nombre des dernières durées de mise à jour prises en compte ; entier >= 1 ; défaut {GARDE_FENETRE}")
        sp.add_argument("--garde-ecarts-types", type=float, default=GARDE_ECARTS_TYPES,
                        help="estimation favorable : médiane de la fenêtre moins ce nombre d'erreurs types ; "
                             f">= 0 ; défaut {GARDE_ECARTS_TYPES:g}")
        sp.add_argument("--garde-confirmations", type=int, default=GARDE_CONFIRMATIONS,
                        help=f"vérifications de suite au-delà de l'échéance avant l'arrêt ; entier >= 1 ; défaut {GARDE_CONFIRMATIONS}")
        sp.add_argument("--garde-facteur-evaluation", type=float, default=FACTEUR_EVALUATION,
                        help="durée d'une ligne de validation rapportée à une séquence d'entraînement, avant toute "
                             f"évaluation mesurée ; > 0 ; défaut {FACTEUR_EVALUATION:g}")
        sp.add_argument("--garde-marge-s", type=float, default=MARGE_FIXE_S,
                        help="secondes réservées aux sauvegardes et au rechargement ; >= 0 ; "
                             f"défaut {MARGE_FIXE_S:g}")
        sp.add_argument("--plafond-usd", type=float,
                        help="dépense maximale de ce processus, depuis son lancement ; convertie en échéance avec "
                             "--prix-horaire-usd, la plus courte des deux échéances l'emportant")
        sp.add_argument("--prix-horaire-usd", type=float,
                        help="prix horaire du pod ; en microqualification, sert aussi à extrapoler le coût")
        if nom == "microqualification":
            sp.add_argument("--etape", required=True, choices=("miniature", "base_8b"))
            sp.add_argument("--tokenizer", required=True)
            sp.add_argument("--remplacer-gabarit", action="store_true")
            sp.add_argument("--pas", type=int, default=3)
            sp.add_argument("--mots-cv", type=int, default=1500)
        else:
            sp.add_argument("--fichier-arret", type=Path)
            sp.add_argument("--tailles-libres", action="store_true", help="écart déclaré au découpage 4250/500/250")
            sp.add_argument("--reprendre-de", type=Path,
                            help="dossier checkpoint-N d'un run précédent : reprise après vérification qu'il s'agit du "
                                 "même run (données, verrou, base, hyperparamètres, arguments, graine, version) ; "
                                 "refus avec le code 5 sinon, avant toute sortie")
            sp.add_argument("--accepter-version-differente", metavar="MOTIF",
                            help="avec --reprendre-de : accepte une autre version du code, pour le motif donné, "
                                 "consigné au manifeste ; aucun autre écart n'est jamais accepté")
    rc = sous.add_parser("recharger")
    rc.add_argument("--base", required=True)
    rc.add_argument("--revision")
    rc.add_argument("--adaptateur", required=True)
    rc.add_argument("--sonde", required=True)
    args = p.parse_args()

    if args.mode == "recharger":
        return mode_recharger(args)
    cree = False          # refus.json / erreur.json only in a folder this process created
    limites = None
    try:
        if args.mode == "figer-versions":
            ecrire_json(args.sortie, P.creer_verrou(P.versions_installees()))
            return P.OK
        if args.longueur_max > 8192:
            raise P.Refus(P.REFUS_LONGUEUR, "longueur_max_superieure_au_contexte_du_modele", args.longueur_max)
        if args.mode in ("microqualification", "entrainement"):
            reglage = reglage_garde(args)
            echeance = echeance_retenue(args.echeance_s, args.plafond_usd, args.prix_horaire_usd)
            args.echeance = Echeance(echeance["secondes"])
            if args.mode == "entrainement":
                accord = args.accepter_version_differente
                if accord is not None and not args.reprendre_de:
                    raise P.Refus(P.REFUS_ENVIRONNEMENT, "accord_de_version_sans_reprise", accord)
                if accord is not None and not accord.strip():
                    raise P.Refus(P.REFUS_ENVIRONNEMENT, "accord_de_version_sans_motif")
                args.reprise = verifier_reprise(args) if args.reprendre_de else None
            signal.signal(signal.SIGTERM, _sigterm)
            active = args.mode == "entrainement" or args.etape == "base_8b"
            args.garde = reglage if active else None
            premier = reglage["apres_pas"] + reglage["confirmations"] - 1
            limites = {"echeance": echeance,
                       "garde_projection": {"active": active, **reglage, "bornes": BORNES_GARDE, "motif": MOTIF_PROJECTION,
                                            "premier_arret_possible_apres_la_mise_a_jour": premier,
                                            # The last update is never stopped: in a microqualification of
                                            # --pas updates, the guard can stop only before the last one.
                                            # In training, the number of updates is known after the data.
                                            "peut_agir": (None if args.mode == "entrainement"
                                                          else active and premier < args.pas)}}
        args.sortie.mkdir(parents=True, exist_ok=False)
        cree = True
        manifeste = {"mode": args.mode, "arguments": {k: v for k, v in vars(args).items() if k not in ("echeance", "garde", "reprise")},
                     "debut": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "protocole": P.protocole(), "code_sha256": code_sha256(),
                     **(limites or {})}
        if args.mode == "verifier-donnees":
            _, _, _, donnees = etape_donnees(
                chemins_donnees(args), lambda: charger_tokenizer(args.tokenizer, P.REVISION, args.remplacer_gabarit),
                args.masque, args.longueur_max, args.troncature, None, args.politique_donnees)
            manifeste.update({"politique_donnees": args.politique_donnees, "donnees": donnees, "conforme": True})
            ecrire_json(args.sortie / "manifeste.json", manifeste)
            print(json.dumps({"conforme": True, "controles": len(donnees["liaison"]["controles"]),
                              "exemples": {k: v["exemples"] for k, v in donnees["preparation"].items()}}))
            return P.OK
        if args.mode == "microqualification":
            return mode_microqualification(args, manifeste)
        return mode_entrainement(args, manifeste)
    except P.Refus as r:
        print(f"REFUS {r.code} {r}", file=sys.stderr)
        if cree:
            ecrire_json(args.sortie / "refus.json", {"code": r.code, "motif": r.motif, "details": r.details})
        return r.code
    except Exception as exc:                   # noqa: BLE001 - outside a run: record, never exit 1 silently
        print(f"ERREUR {type(exc).__name__}: {exc}", file=sys.stderr)
        if cree:
            ecrire_json(args.sortie / "erreur.json", {"statut": "exception", "type": type(exc).__name__,
                                                      "message": str(exc)[:1000], "pile": traceback.format_exc()[-3000:]})
        return P.ECHEC_QUALIFICATION


if __name__ == "__main__":
    raise SystemExit(main())
