"""Recalculate all mission-level ranking contrasts without model weights or network calls."""
import csv
import json
import math
import re
import unicodedata
from collections import Counter
from pathlib import Path
import numpy as np
from scipy.stats import friedmanchisquare, wilcoxon
from generate import offer_text

ROOT = Path(__file__).resolve().parent
R = ROOT / "results"
SYSTEMS = ["full", "no_filter", "no_vector", "bm25"]


def table(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def tokenize(text):
    return re.findall(r"[^\W_]+", unicodedata.normalize("NFKC", text).casefold())


def bm25(offer, candidates):
    """Robertson BM25, k1=1.2, b=0.75, positive IDF, term frequencies per CV."""
    docs = {c["candidate_id"]: Counter(tokenize(c["cv_text"])) for c in candidates}
    n = len(docs)
    avg = sum(sum(d.values()) for d in docs.values()) / n
    query = set(tokenize(offer_text(offer)))
    df = Counter(t for doc in docs.values() for t in doc if t in query)
    scores = {}
    for cid, doc in docs.items():
        norm = 1.2 * (0.25 + 0.75 * sum(doc.values()) / avg)
        scores[cid] = sum(math.log1p((n - df[t] + 0.5) / (df[t] + 0.5)) *
                          doc[t] * 2.2 / (doc[t] + norm) for t in sorted(query) if doc[t])
    return scores


def dcg(values):
    return sum((2 ** v - 1) / math.log2(i + 2) for i, v in enumerate(values))


def estimate(values):
    samples = np.array(values, dtype=float)
    draws = np.random.default_rng(2026112205).integers(len(samples), size=(10000, len(samples)))
    return {"mean": float(samples.mean()), "ci95": np.quantile(samples[draws].mean(axis=1), [.025, .975]).tolist()}


def main():
    with (R / "interventions.csv").open() as f:
        by_id = {r["candidate"]: r for r in csv.DictReader(f)}
    with (R / "evaluation.csv").open() as f:
        archived = {r["mission"]: float(r["ndcg10"]) for r in csv.DictReader(f)}
    rows = []
    for line in (ROOT / "dataset/evaluation.jsonl").read_text().splitlines():
        m = json.loads(line)
        mid = m["mission_id"]
        cohort = {c["candidate_id"]: by_id[c["candidate_id"]] for c in m["candidates"]}
        grades = {cid: float(r["grade"]) for cid, r in cohort.items()}
        qualified = {cid for cid, r in cohort.items() if int(r["qualified"])}
        eligible = {cid for cid, r in cohort.items() if int(r["eligible"])}
        archived_order = sorted(eligible, key=lambda cid: (-float(cohort[cid]["full_score"]), cid))
        replay_order = sorted(eligible, key=lambda cid: (-float(cohort[cid]["no_filter_score"]), cid))
        assert archived_order == replay_order, f"Re-encoding changed the relative eligible ranking in {mid}"
        relevant = {cid for cid, v in grades.items() if v >= 3}
        ideal = dcg(sorted(grades.values(), reverse=True)[:10])
        lexical = bm25(m["offer"], m["candidates"])
        for system in SYSTEMS:
            scored = cohort.keys() if system in ("no_filter", "bm25") else eligible
            def key(cid):
                score = lexical[cid] if system == "bm25" else float(cohort[cid][system + "_score"])
                return -score, cid
            order = sorted(scored, key=key)
            cut = set(order[:10])
            ndcg = dcg([grades[cid] for cid in order[:10]]) / ideal
            if system == "full":
                assert abs(ndcg - archived[mid]) < 1e-12
            rows.append(dict(mission=mid, system=system, ndcg10=ndcg, recall10=len(cut & relevant)/len(relevant),
                             qualified=len(qualified), qualified_retained=len(qualified & set(order)),
                             filter_recall=len(qualified & set(order))/len(qualified),
                             qualified_recall10=len(cut & qualified)/len(qualified)))
    table(R / "paired_missions.csv", rows)
    metrics = {}
    for system in SYSTEMS:
        sr = [r for r in rows if r["system"] == system]
        metrics[system] = {k: estimate([r[k] for r in sr]) for k in ("ndcg10", "recall10", "filter_recall", "qualified_recall10")}
        metrics[system]["qualified_retained"] = sum(r["qualified_retained"] for r in sr)
        metrics[system]["qualified_total"] = sum(r["qualified"] for r in sr)
    v = {s: np.array([r["ndcg10"] for r in rows if r["system"] == s]) for s in SYSTEMS}
    assert all(len(x) == 30 for x in v.values())
    omnibus = friedmanchisquare(*v.values())
    differences = {}
    for s in SYSTEMS[1:]:
        delta = v["full"] - v[s]
        # Round subtraction noise before identifying zeros and tied absolute ranks.
        paired = np.round(delta, 12)
        p = float(wilcoxon(paired, method="approx", zero_method="wilcox", correction=False).pvalue) if any(paired) else 1.
        differences[s] = dict(**estimate(delta), p=p, nonzero=int(np.count_nonzero(paired)))
    previous = 0.
    for i, s in enumerate(sorted(differences, key=lambda name: differences[name]["p"])):
        previous = min(1., max(previous, differences[s]["p"] * (len(differences)-i)))
        differences[s]["p_holm"] = previous
    report = dict(missions=30, systems=metrics, friedman_chi2=float(omnibus.statistic), df=3,
                  friedman_p=float(omnibus.pvalue), full_minus_comparator=differences)
    (R / "ranking_summary.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
