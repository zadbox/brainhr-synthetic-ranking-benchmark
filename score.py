"""Score all candidates, including those originally filtered, with the frozen CPU encoder."""
import csv
import json
import sys
from pathlib import Path
import numpy as np
import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
from brainhr_plus import prerank, scoring
from brainhr_plus.embed import SentenceTransformerEmbedder


def main():
    torch.set_num_threads(2)
    missions = [json.loads(line) for line in (ROOT / "dataset/evaluation.jsonl").read_text().splitlines()]
    vocab = set()
    for m in missions:
        offer = m["offer"]
        vocab.update(offer["sections"].values())
        vocab.update(offer["must_have"] + offer["nice_to_have"] + offer["experience_criteria"])
        for c in m["candidates"]:
            cv = c["cv_gold"]
            vocab.update(prerank._segments(cv))
            vocab.update(prerank._section_texts(cv).values())
            vocab.update(" ".join([str(e.get("poste", "")), *map(str, e.get("missions", []))])
                         for e in cv["experiences_professionnelles"])
    ordered = sorted(vocab)
    protocol = json.loads((ROOT / "results/protocol.json").read_text())
    model, revision = protocol["encoder"].split("@")
    encoder = SentenceTransformerEmbedder(model, device="cpu", revision=revision)
    vectors = dict(zip(ordered, encoder.encode(ordered)))

    class FrozenVectors:
        def encode(self, inputs):
            return np.stack([vectors[x] for x in inputs])

    vectors_api = FrozenVectors()
    synonyms = json.loads((ROOT / "configuration/synonyms.json").read_text())
    cfg = scoring.ScoringConfig(reference_date=protocol["fixed_date"], tau=protocol["tau"])
    switches = prerank.PipelineSwitches(phi=False, rerank=False)
    with (ROOT / "results/numeric_scores.csv").open() as source:
        archive = {r["candidate"]: r for r in csv.DictReader(source) if r["split"] == "eval"}
    rows = []
    for m in missions:
        for c in m["candidates"]:
            cid = c["candidate_id"]
            r = archive[cid]
            record = prerank.CandidateRecord(cid, c["cv_text"], c["cv_gold"], True)
            score = prerank.score_candidate(m["offer"], record, vectors_api, cfg, switches, synonyms)
            eligible = int(all(item["score"] >= cfg.tau for item in score.must_have))
            assert eligible == int(r["phi"])
            if eligible:
                assert abs(score.s_pen - float(r["penalized_score"])) < 0.00001
            rows.append(dict(mission=m["mission_id"], candidate=cid, grade=c["relevance"], qualified=c["phi_gt"],
                             eligible=eligible, full_score=float(r["penalized_score"]),
                             no_filter_score=score.s_pen, no_vector_score=(1 - cfg.alpha) ** score.nice_missing))
    assert len(rows) == 750
    with (ROOT / "results/interventions.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
