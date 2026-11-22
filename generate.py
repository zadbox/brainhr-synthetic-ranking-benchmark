"""Recreate the two frozen synthetic splits and verify every identity, CV and label."""
import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from brainhr_plus.synthetic import DOMAINS, make_mission


def csv_index(name):
    with (ROOT / "results" / name).open() as source:
        return {r["candidate"]: r for r in csv.DictReader(source)}


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def offer_text(offer):
    return " ".join([offer["title"], *offer["must_have"], *offer["nice_to_have"],
                     *(offer["sections"][key] for key in sorted(offer["sections"]))])


def main():
    identities = csv_index("units.csv")
    scores = csv_index("numeric_scores.csv")
    seen = set()
    summary = {}
    for index, (split, name, templates) in enumerate([
        ("cal", "calibration", (0, 1, 2, 3)), ("eval", "evaluation", (4, 5, 6, 7))
    ]):
        fields = {key: Counter() for key in ("domain", "language", "template_id", "archetype", "phi_gt", "relevance")}
        with (ROOT / "dataset" / (name + ".jsonl")).open("w") as file:
            for i in range(30):
                domain = sorted(DOMAINS)[i % len(DOMAINS)]
                m = make_mission(f"r5-{split}-{i:02}", domain, 25, 2026112205 + index * 1000 + i, templates)
                fields["domain"][domain] += 1
                offer_hash = digest(offer_text(m["offer"]))
                records = []
                for c in m["candidates"]:
                    cid = c["candidate_id"]
                    ref = identities[cid]
                    assert cid not in seen and ref["split"] == split and ref["mission"] == m["mission_id"]
                    assert ref["offer"] == m["offer"]["offer_id"] and ref["offer_sha256"] == offer_hash
                    assert ref["cv_sha256"] == digest(c["cv_text"]) and ref["template"] == c["template_id"]
                    assert float(scores[cid]["grade"]) == c["relevance"]
                    seen.add(cid)
                    for key in fields.keys() - {"domain"}:
                        fields[key][c[key]] += 1
                    records.append({key: c[key] for key in ("candidate_id", "cv_text", "cv_gold", "phi_gt",
                                                              "relevance", "template_id", "archetype", "language")})
                item = dict(mission_id=m["mission_id"], domain=domain, offer=m["offer"], candidates=records)
                file.write(json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n")
        summary[name] = fields
    assert len(seen) == len(scores) == len(identities) == 1500
    (ROOT / "results/composition.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
