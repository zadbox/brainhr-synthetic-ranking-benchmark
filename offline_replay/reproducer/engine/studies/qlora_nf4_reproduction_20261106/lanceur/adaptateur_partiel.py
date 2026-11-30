#!/usr/bin/env python3
"""Fallback after a stopped training: the adapter of the LAST SEALED CHECKPOINT, for predictions only.

  python3 -I -B adaptateur_partiel.py choisir --run RUN --sortie CHOIX.json

RUN is the launcher's run folder (sorties_entrainement/entrainement/entrainement). Used by
campagne/entrainer_sur_pod.sh when the training step ends with code 7 (a stop: projection guard, deadline,
stop file or SIGTERM, all of them graceful), so that a stopped run still yields predictions instead of none.
No guard is disarmed: the training stopped as its guards decided; the predictions keep their own deadlines,
the campaign its work limit and the guardian its last-resort stop.

Accepted only when:
  - RUN/statut.json says « arrete » (never after « exception », « echec_numerique », « refuse_modele »,
    « arrete_avant_chargement » or a normal end « termine »);
  - a checkpoint RUN/points/checkpoint-N has an intact seal (lancer_qlora_nf4.NOM_SCEAU): the identity matches
    its fingerprint, every sealed file is present and identical, nothing was added (file or folder), the
    adapter files (adapter_model.safetensors, adapter_config.json) are sealed, and trainer_state.json gives
    the step N of the seal. The highest such N is chosen; a damaged later checkpoint is skipped and named.
Writes CHOIX.json (new file): the checkpoint, its step out of the total, the SHA-256 of the seal and of the
adapter files, the stop recorded by the launcher, and « statut »: « adaptateur_partiel » — never to be
presented as the final adapter. Prints the checkpoint path. Exit 0 when chosen; 6 otherwise (nothing written).
"""
from __future__ import annotations

import argparse
import datetime
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import lancer_qlora_nf4 as L  # noqa: E402  (seal format: NOM_SCEAU, entrees_du_point, empreinte_identite, sha256_flux)

FICHIERS_ADAPTATEUR = ("adapter_model.safetensors", "adapter_config.json")
OK, NON = 0, 6


class Refus(Exception):
    pass


def defaut_du_point(point: Path) -> str | None:
    """Why this checkpoint's seal does not hold (or None when it holds)."""
    nom = point.name
    if not (nom.startswith("checkpoint-") and nom[len("checkpoint-"):].isdigit()):
        return "nom_inattendu"
    pas = int(nom[len("checkpoint-"):])
    try:
        sceau = json.loads((point / L.NOM_SCEAU).read_text(encoding="utf-8"))
        etat = json.loads((point / "trainer_state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "non_scelle_ou_illisible"
    if not isinstance(sceau, dict) or L.empreinte_identite(sceau.get("identite")) != sceau.get("identite_sha256"):
        return "sceau_altere"
    scelles = sceau.get("fichiers_sha256") or {}
    if any(f not in scelles for f in FICHIERS_ADAPTATEUR):
        return "adaptateur_non_scelle"
    fichiers, dossiers = L.entrees_du_point(point)
    parents = {p.as_posix() for n in scelles for p in Path(n).parents if p.as_posix() != "."}
    if (set(fichiers) - set(scelles)) or (set(dossiers) - parents):
        return "entrees_non_scellees"
    if any(not (point / n).is_file() or L.sha256_flux(point / n) != h for n, h in scelles.items()):
        return "fichiers_differents_du_sceau"
    if not (etat.get("global_step") == sceau.get("pas") == pas):
        return "pas_incoherent"
    return None


def choisir(run: Path) -> dict:
    run = Path(run)
    try:
        statut = json.loads((run / "statut.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        raise Refus("statut_du_run_illisible") from None
    if statut.get("statut") != "arrete":
        raise Refus(f"run_non_arrete : {statut.get('statut')}")
    points = sorted((p for p in (run / "points").glob("checkpoint-*") if p.is_dir() and p.name[len("checkpoint-"):].isdigit()),
                    key=lambda p: int(p.name[len("checkpoint-"):]), reverse=True)
    ecartes = []
    for point in points:
        defaut = defaut_du_point(point)
        if defaut is None:
            sceau = json.loads((point / L.NOM_SCEAU).read_text(encoding="utf-8"))
            return {"statut": "adaptateur_partiel", "point_de_controle": str(point.resolve()), "pas": sceau["pas"],
                    "pas_total": sceau.get("pas_total"), "sceau_sha256": L.sha256_flux(point / L.NOM_SCEAU),
                    "adaptateur_sha256": {f: sceau["fichiers_sha256"][f] for f in FICHIERS_ADAPTATEUR},
                    "arret_du_lanceur": statut.get("arret"), "points_ecartes": ecartes,
                    "texte": ("entraînement arrêté avant la fin par ses gardes ; prédictions faites avec l'adaptateur du dernier "
                              "point de contrôle scellé ; résultat PARTIEL, jamais présenté comme l'adaptateur final"),
                    "choisi_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")}
        ecartes.append({"point": point.name, "motif": defaut})
    raise Refus(f"aucun_point_de_controle_scelle_intact : {ecartes}")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sous = p.add_subparsers(dest="mode", required=True)
    c = sous.add_parser("choisir")
    c.add_argument("--run", required=True, type=Path)
    c.add_argument("--sortie", required=True, type=Path, help="fichier créé ici ; jamais écrasé")
    a = p.parse_args(argv)
    if a.sortie.exists():
        print(f"REFUS sortie_existante {a.sortie}", file=sys.stderr)
        return NON
    try:
        choix = choisir(a.run)
    except Refus as r:
        print(f"REFUS {r}", file=sys.stderr)
        return NON
    a.sortie.write_text(json.dumps(choix, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(choix["point_de_controle"])
    return OK


if __name__ == "__main__":
    raise SystemExit(main())
