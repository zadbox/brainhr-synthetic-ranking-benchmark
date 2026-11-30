#!/usr/bin/env python3
"""Entrée de campagne: impose les empreintes locales figées avant toute évaluation."""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluer_quatre_roles as E


def verifier_contrat(test_sha, inputs_sha, contrat):
    if (
        test_sha != contrat["files"]["test"]["sha256"]
        or inputs_sha != contrat["test_inputs_sha256"]
    ):
        raise E.Refus(E.REFUS_DONNEES, "corpus_non_conforme_au_gel")
    if (
        contrat["confirmatory_test_reserved"] is not False
        or contrat["status"] != "exploratory_development_only"
    ):
        raise E.Refus(E.REFUS_ENVIRONNEMENT, "perimetre_campagne_inattendu")


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--test-sha256", required=True)
    p.add_argument("--empreinte-entrees", required=True)
    p.add_argument("--gel", type=Path, default=E.ICI / E.NOM_GEL)
    try:
        a, _ = p.parse_known_args(argv)
        E.verifier_gel(a.gel)
        contrat = json.loads((E.ICI / "CORPUS_FIGE.json").read_text())
        verifier_contrat(a.test_sha256, a.empreinte_entrees, contrat)
    except E.Refus as exc:
        print(str(exc), file=sys.stderr)
        return exc.code
    return E.main(argv)


if __name__ == "__main__":
    raise SystemExit(main())
