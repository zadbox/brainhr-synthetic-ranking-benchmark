#!/usr/bin/env python3
"""Data custodian: audit the three splits strictly and seal them before any training.

  python3 -I -B sceller.py --train T.jsonl --validation V.jsonl --test X.jsonl --sortie DIR

Checks the row contract first (pair_id on every row, unique across splits; cv_text and
offer_text present verbatim in the user message). Writes DIR/audit.json (identifiers and
cv_text by brainhr_plus.splits.audit_splits, every separation required; effective content
user + assistant, exact and near duplicates; row and file hashes), DIR/empreintes_test.json
(hashes of the test identifiers and contents, no test text) and DIR/scellement.json (hashes
of the train/validation files, of the two previous files and of the audit code).
Exit 3 and no sealing when anything fails. Only the custodian reads the test file;
the training host receives the train/validation files and the three files of DIR.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# Under python -I the script's own directory is not on sys.path; add it explicitly.
sys.path.insert(0, str(Path(__file__).resolve().parent))
import protocole as P  # noqa: E402


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    for nom in ("train", "validation", "test", "sortie"):
        p.add_argument(f"--{nom}", required=True, type=Path)
    args = p.parse_args()
    try:
        sc = P.sceller(args.train, args.validation, args.test, args.sortie)
    except P.Refus as r:
        print(f"REFUS {r.code} {r}", file=sys.stderr)
        return r.code
    print(json.dumps(sc, indent=1, ensure_ascii=False))
    return P.OK


if __name__ == "__main__":
    raise SystemExit(main())
