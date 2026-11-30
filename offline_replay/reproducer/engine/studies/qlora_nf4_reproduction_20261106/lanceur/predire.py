#!/usr/bin/env python3
"""Deterministic predictions on the inputs of the sealed test split, for the evaluation (Extract pilot).

  python -I -B predire.py --entrees ENTREES --scellement-dir SCELLE --base BASE --verrou VERROU.json
                          --sortie DOSSIER --jetons-sortie-max N --echeance-s S [--adaptateur ADAPTATEUR]

ENTREES holds the test INPUTS only (jeu_scelle.py entrees, made locally by the custodian): each
test row without its answer, with its manifest. The answers never reach this program nor the pod;
the evaluation runs locally, against the sealed test (PLAN_SCELLEMENT_PILOTE.md).

Model: the local copy of the base, proved byte-identical to the pinned revision (base_verifiee),
loaded in NF4 and prepared exactly as for the launcher's reload; with --adaptateur, a LoRA adapter
on top (PEFT); without it, the base alone (the untuned reference). No network, no external API.

Each prompt is the input's conversation with the generation prompt, encoded as protocole.encoder
encodes the unsupervised part of a training row (same template, same tokenisation, same checks).
Decoding is greedy (no sampling, one beam), at most N new tokens, stopping at <|eot_id|>, under the
bf16 autocast of training; the same inputs and settings for the base and the adapter.

Output format, frozen (an Extract evaluator reads it; not to be changed without notice):
predictions.jsonl, one JSON object per input, in the input order, written and synced as soon as it
is done (a killed pod keeps what is done), with exactly these keys:
  index           position of the input in entrees_test.jsonl (0, 1, ...)
  pair_id         identifier of the test row
  entree_sha256   SHA-256 of the input's messages (jeu_scelle.empreinte_entree): the local
                  evaluation pairs the prediction with its own test row through it
  invite_sha256   SHA-256 of the prompt token ids
  jetons_entree   prompt length, in tokens
  jetons_sortie   generated tokens, the final <|eot_id|> included when generated
  fin             « eos » (end token generated), « longueur_max » (bound reached without it) or
                  « autre »
  sortie_brute    generated text, special tokens removed, nothing else changed
  json            the raw output parsed as one JSON object (strict: nothing repaired), or null
  erreur_analyse  null when « json » is an object, else why not
  latence_s       wall time of the generation, synchronised on GPU
  fin_utc         UTC time the line was written
A truncated or invalid output is kept and counted like any other. manifeste.json holds the SHA-256
of the inputs, their manifest and the sealing files, of each adapter file (written before the model
is loaded), and of the code; versions, GPU and the generation settings.

Refusals, all before any output: arguments, existing output or incomplete adapter (5); inputs not
matching the sealing, carrying an answer or a field too many (3); prompt plus N over the
8 192-token context (4); environment, lock, base copy, template (5; 2 without CUDA). Then: exit 0
when every input is predicted; 7 when the deadline or SIGTERM stops the run between two inputs
(lines done are kept; one generation already started is not cut); 6 on any other failure.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import signal
import statistics
import sys
import time
import traceback
from pathlib import Path

# Under python -I the script's own directory is not on sys.path; add it explicitly.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import protocole as P  # noqa: E402
import jeu_scelle as J  # noqa: E402
import lancer_qlora_nf4 as L  # noqa: E402  (environment, base copy, tokenizer, model loading, code hashes)

CONTEXTE = 8192                         # Llama 3 8B context; prompt + output bound must fit
FICHIERS_ADAPTATEUR = ("adapter_model.safetensors", "adapter_config.json")
SIGNAL = {"recu": False}


def _sigterm(*_):
    SIGNAL["recu"] = True


def maintenant_utc() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="milliseconds")


def sha256_objet(objet) -> str:
    return hashlib.sha256(json.dumps(objet, separators=(",", ":")).encode()).hexdigest()


def analyser(texte: str) -> tuple[dict | None, str | None]:
    """The raw output parsed as one JSON object, or why it is not one. Strict: nothing is
    repaired, no text is cut around the object; the evaluation decides what to make of it."""
    try:
        objet = json.loads(texte.strip())
    except ValueError as exc:
        return None, f"{type(exc).__name__}: {exc}"
    if not isinstance(objet, dict):
        return None, f"pas un objet JSON : {type(objet).__name__}"
    return objet, None


def ids_invite(tok, messages: list[dict]) -> list[int]:
    """The prompt of an input (no answer): the very computation protocole.encoder makes for the
    unsupervised prefix of a training row, with its checks on the special tokens."""
    texte = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tok(texte, add_special_tokens=False)["input_ids"]
    bos = tok.bos_token_id
    if not ids or ids[0] != bos or ids.count(bos) != 1:
        raise P.Refus(P.REFUS_DONNEES, "jetons_speciaux_inattendus", {"premier": ids[0] if ids else None})
    return ids


def invites(tok, entrees: list[dict], jetons_sortie_max: int) -> list[dict]:
    """The prompt of each input. Refused (code 4) when a prompt plus the output bound exceed the
    context."""
    resultat, trop = [], []
    for i, entree in enumerate(entrees):
        invite = ids_invite(tok, entree["messages"])
        if len(invite) + jetons_sortie_max > CONTEXTE:
            trop.append({"pair_id": entree.get("pair_id"), "jetons_invite": len(invite)})
        resultat.append({"index": i, "pair_id": entree.get("pair_id"), "entree_sha256": J.empreinte_entree(entree["messages"]),
                         "input_ids": invite, "invite_sha256": sha256_objet(invite)})
    if trop:
        raise P.Refus(P.REFUS_LONGUEUR, "invite_et_borne_de_sortie_au_dela_du_contexte",
                      {"jetons_sortie_max": jetons_sortie_max, "contexte": CONTEXTE, "lignes": trop[:50]})
    return resultat


def generateur_glouton(model, eos_id: int, jetons_max: int):
    """generer(ids) -> (new token ids, end): greedy, one beam, at most « jetons_max » new tokens,
    stopping at « eos_id »; under the bf16 autocast used in training and at reload. End: « eos »,
    « longueur_max » (bound reached without eos) or « autre »."""
    import torch

    def generer(ids: list[int]) -> tuple[list[int], str]:
        x = torch.tensor([ids], device=model.device)
        with torch.no_grad(), torch.autocast(device_type=model.device.type, dtype=torch.bfloat16):
            y = model.generate(input_ids=x, attention_mask=torch.ones_like(x), do_sample=False, num_beams=1,
                               max_new_tokens=jetons_max, eos_token_id=eos_id, pad_token_id=eos_id, use_cache=True)
        if model.device.type == "cuda":
            torch.cuda.synchronize()          # the latency must include the whole generation
        nouveaux = y[0, len(ids):].tolist()
        fin = "eos" if nouveaux and nouveaux[-1] == eos_id else "longueur_max" if len(nouveaux) >= jetons_max else "autre"
        return nouveaux, fin
    return generer


def predire_lignes(lots: list[dict], generer, decoder, sortie: Path, fin_echeance: float) -> dict:
    """Each prompt in order; one JSON line per row in predictions.jsonl, synced at once. Stops
    between two rows at the deadline or on SIGTERM. Returns the summary for the manifest."""
    faites, arret, latences, valides, fins = 0, None, [], 0, {}
    with (Path(sortie) / "predictions.jsonl").open("a", encoding="utf-8") as f:
        for lot in lots:
            motif = P.motif_arret(None, fin_echeance, time.monotonic(), SIGNAL["recu"])
            if motif:
                arret = {"motif": motif, "lignes_faites": faites}
                break
            t0 = time.perf_counter()
            nouveaux, fin = generer(lot["input_ids"])
            latence = time.perf_counter() - t0
            brute = decoder(nouveaux)
            objet, erreur = analyser(brute)
            ligne = {"index": lot["index"], "pair_id": lot["pair_id"], "entree_sha256": lot["entree_sha256"],
                     "invite_sha256": lot["invite_sha256"],
                     "jetons_entree": len(lot["input_ids"]), "jetons_sortie": len(nouveaux), "fin": fin,
                     "sortie_brute": brute, "json": objet, "erreur_analyse": erreur, "latence_s": latence,
                     "fin_utc": maintenant_utc()}
            f.write(json.dumps(ligne, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
            faites += 1
            latences.append(latence)
            valides += objet is not None
            fins[fin] = fins.get(fin, 0) + 1
    return {"lignes": len(lots), "faites": faites, "arret": arret, "json_valides": valides, "fins": fins,
            "latence_s": ({"mediane": statistics.median(latences), "max": max(latences), "total": sum(latences)}
                          if latences else None)}


def empreintes_adaptateur(dossier: Path) -> dict:
    """SHA-256 of every file of the adapter folder (relative paths); refused (5) when a file PEFT
    needs is missing."""
    dossier = Path(dossier)
    manquants = [n for n in FICHIERS_ADAPTATEUR if not (dossier / n).is_file()]
    if manquants:
        raise P.Refus(P.REFUS_ENVIRONNEMENT, "adaptateur_incomplet", {"dossier": str(dossier), "manquants": manquants})
    return {f.relative_to(dossier).as_posix(): J.sha256_flux(f) for f in sorted(dossier.rglob("*")) if f.is_file()}


def charger_modele(base_source: str, revision: str | None, adaptateur: Path | None):
    """The launcher's reload path (mode recharger): NF4 base, prepared as in training, then the
    adapter if any; evaluation mode."""
    model = L.preparer_kbit(L.charger_base(base_source, revision), False)
    if adaptateur is not None:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, str(adaptateur))
    model.train(False)
    return model


def code_sha256() -> dict:
    ici = Path(__file__).resolve().parent
    return {**L.code_sha256(), "lanceur/predire.py": J.sha256_flux(ici / "predire.py"),
            "lanceur/jeu_scelle.py": J.sha256_flux(ici / "jeu_scelle.py")}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--entrees", required=True, type=Path,
                   help="entrées du test seules (entrees_test.jsonl et son manifeste), jamais les réponses")
    p.add_argument("--scellement-dir", required=True, type=Path, help="audit.json, empreintes_test.json, scellement.json")
    p.add_argument("--base", required=True, type=Path, help="copie locale de la base, vérifiée identique à la révision fixée")
    p.add_argument("--verrou", required=True, type=Path)
    p.add_argument("--sortie", required=True, type=Path, help="dossier créé ici ; jamais réutilisé")
    p.add_argument("--jetons-sortie-max", required=True, type=int,
                   help="borne des jetons générés par exemple ; aucun défaut (choix expérimental)")
    p.add_argument("--echeance-s", required=True, type=float, help="durée maximale du processus ; nombre fini > 0")
    p.add_argument("--adaptateur", type=Path, help="adaptateur LoRA ; sans lui, la base seule")
    args = p.parse_args(argv)
    signal.signal(signal.SIGTERM, _sigterm)
    cree, manifeste = False, None
    try:
        if not (1 <= args.jetons_sortie_max <= CONTEXTE):
            raise P.Refus(P.REFUS_ENVIRONNEMENT, "jetons_sortie_max_invalide", args.jetons_sortie_max)
        echeance = L.Echeance(args.echeance_s)
        if args.sortie.exists():
            raise P.Refus(P.REFUS_ENVIRONNEMENT, "sortie_existante", str(args.sortie))
        adaptateur = ({"dossier": str(args.adaptateur), "fichiers_sha256": empreintes_adaptateur(args.adaptateur)}
                      if args.adaptateur is not None else None)
        entrees, test = J.verifier_entrees(args.entrees, args.scellement_dir)
        environnement = L.etape_environnement(args.verrou)
        base, revision, info_base = L.etape_base(args.base)
        tok, info_tok = L.charger_tokenizer(str(args.base), P.REVISION, remplacer=False)
        lots = invites(tok, entrees, args.jetons_sortie_max)
        args.sortie.mkdir(parents=True, exist_ok=False)
        cree = True
        eos = tok.convert_tokens_to_ids(P.EOT)
        entrees = [len(lot["input_ids"]) for lot in lots]
        manifeste = {
            "mode": "predire", "debut_utc": maintenant_utc(), "arguments": {k: str(v) for k, v in vars(args).items()},
            "code_sha256": code_sha256(), "entrees": test,
            "modele": {"nature": "base_nf4_et_adaptateur" if adaptateur else "base_nf4", "base": info_base,
                       "revision": P.REVISION, "adaptateur": adaptateur},
            "tokenizer": info_tok, "environnement": environnement,
            "generation": {"glouton": True, "do_sample": False, "num_beams": 1, "max_new_tokens": args.jetons_sortie_max,
                           "eos_token_id": eos, "pad_token_id": eos, "autocast": "bfloat16", "use_cache": True},
            "invites": {"lignes": len(lots), "jetons_entree": {"min": min(entrees), "max": max(entrees), "total": sum(entrees)}},
            "statut": "en_cours"}
        L.ecrire_json(args.sortie / "manifeste.json", manifeste)
        model = charger_modele(base, revision, args.adaptateur)
        resume = predire_lignes(lots, generateur_glouton(model, eos, args.jetons_sortie_max),
                                lambda ids: tok.decode(ids, skip_special_tokens=True), args.sortie, echeance.fin)
        code = P.ARRETE if resume["arret"] else P.OK
        manifeste.update(resultats=resume, statut="arrete" if resume["arret"] else "termine", code_sortie=code,
                         fin_utc=maintenant_utc())
        L.ecrire_json(args.sortie / "manifeste.json", manifeste)
        print(json.dumps({"statut": manifeste["statut"], "code_sortie": code, "faites": resume["faites"],
                          "lignes": resume["lignes"], "json_valides": resume["json_valides"]}))
        return code
    except P.Refus as r:
        print(f"REFUS {r.code} {r}", file=sys.stderr)
        if cree:
            L.ecrire_json(args.sortie / "refus.json", {"code": r.code, "motif": r.motif, "details": r.details})
        return r.code
    except Exception as exc:                   # noqa: BLE001 - recorded, never a silent exit 1
        print(f"ERREUR {type(exc).__name__}: {exc}", file=sys.stderr)
        if cree:
            L.ecrire_json(args.sortie / "manifeste.json", {**(manifeste or {}), "statut": "exception",
                                                         "code_sortie": P.ECHEC_QUALIFICATION,
                                                         "exception": {"type": type(exc).__name__, "message": str(exc)[:1000],
                                                                       "pile": traceback.format_exc()[-3000:]}})
        return P.ECHEC_QUALIFICATION


if __name__ == "__main__":
    raise SystemExit(main())
