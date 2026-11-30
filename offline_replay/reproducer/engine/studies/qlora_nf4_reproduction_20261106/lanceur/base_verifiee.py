#!/usr/bin/env python3
"""Prove that a local copy of the base model is byte-identical to the pinned Meta revision.

  python3 -I -B base_verifiee.py --dossier DIR [--sortie RAPPORT.json]

The reference is the public file metadata of meta-llama/Meta-Llama-3-8B-Instruct at
revision 8afb486c (../preuves/hf_api_2026-11-06/meta_llama3_8b_instruct_8afb486c_fichiers.json):
SHA-256 of the LFS weight files, git blob ids of the text files. Every file the loader and
the tokenizer read must be present and identical. Any other file is an error, except the
documentation files and what lies under original/ or .cache/: transformers would load a
model.safetensors before the index, and peft would apply an adapter_config.json it finds.
This lets a public, non-gated copy be used without any token: only the bytes count, not
where they were downloaded from. It does not change the licence that applies to them.
Exit 0 identical, 5 otherwise. Standard library only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ICI = Path(__file__).resolve().parent
REFERENCE = ICI.parent / "preuves/hf_api_2026-11-06/meta_llama3_8b_instruct_8afb486c_fichiers.json"
REVISION = "8afb486c1db24fe5011ec46dfbe5b5dccdb575c2"
REQUIS = ("config.json", "generation_config.json", "model.safetensors.index.json",
          "model-00001-of-00004.safetensors", "model-00002-of-00004.safetensors",
          "model-00003-of-00004.safetensors", "model-00004-of-00004.safetensors",
          "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json")
TOLERES = ("README.md", "LICENSE", "USE_POLICY.md", ".gitattributes")
DOSSIERS_TOLERES = ("original", ".cache")
CODE_ECART = 5


def sha256(chemin: Path) -> str:
    h = hashlib.sha256()
    with chemin.open("rb") as f:
        for bloc in iter(lambda: f.read(1 << 24), b""):
            h.update(bloc)
    return h.hexdigest()


def blob_git(chemin: Path) -> str:
    """Git blob id: sha1 of « blob <size>\\0 » followed by the content."""
    octets = chemin.read_bytes()
    return hashlib.sha1(b"blob %d\x00" % len(octets) + octets).hexdigest()


def reference(chemin: Path = REFERENCE) -> dict:
    d = json.loads(chemin.read_text(encoding="utf-8"))
    if d.get("sha") != REVISION:
        raise ValueError(f"métadonnées d'une autre révision : {d.get('sha')}")
    return {s["rfilename"]: s for s in d["siblings"]}


def verifier(dossier: Path, ref: dict | None = None) -> dict:
    par_defaut = ref is None
    ref = reference() if par_defaut else ref
    fichiers, ecarts = {}, []
    for nom in REQUIS:
        attendu = ref.get(nom)
        p = dossier / nom
        if attendu is None:
            ecarts.append(f"{nom} : absent de la référence")
            continue
        if not p.is_file():
            ecarts.append(f"{nom} : absent de la copie")
            continue
        if p.stat().st_size != attendu["size"]:
            ecarts.append(f"{nom} : taille {p.stat().st_size}, attendu {attendu['size']}")
            continue
        lfs = (attendu.get("lfs") or {}).get("sha256")
        obtenu = sha256(p) if lfs else blob_git(p)
        cible = lfs or attendu["blobId"]
        fichiers[nom] = {"methode": "sha256" if lfs else "blob_git", "empreinte": obtenu, "identique": obtenu == cible}
        if obtenu != cible:
            ecarts.append(f"{nom} : empreinte différente")
    tolere, refuse = [], []
    for p in sorted(dossier.rglob("*")):
        if not (p.is_file() or p.is_symlink()):
            continue
        rel = p.relative_to(dossier)
        if str(rel) in REQUIS:
            continue
        (tolere if (str(rel) in TOLERES or rel.parts[0] in DOSSIERS_TOLERES) else refuse).append(str(rel))
    ecarts += [f"{x} : fichier non attendu, susceptible d'être chargé" for x in refuse]
    return {"revision_de_reference": REVISION, "reference_sha256": sha256(REFERENCE) if par_defaut else None,
            "dossier": str(dossier), "fichiers": fichiers, "fichiers_toleres_non_lus": tolere,
            "fichiers_refuses": refuse, "ecarts": ecarts, "identique": not ecarts}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dossier", required=True, type=Path)
    p.add_argument("--sortie", type=Path)
    args = p.parse_args()
    r = verifier(args.dossier)
    texte = json.dumps(r, indent=2, ensure_ascii=False)
    if args.sortie:
        args.sortie.write_text(texte, encoding="utf-8")
    print(json.dumps({"identique": r["identique"], "ecarts": r["ecarts"]}, ensure_ascii=False))
    return 0 if r["identique"] else CODE_ECART


if __name__ == "__main__":
    sys.exit(main())
