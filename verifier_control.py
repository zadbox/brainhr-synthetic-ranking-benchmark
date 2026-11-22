"""Native verifier ablation using generator-produced sectional evidence on the frozen shortlist."""
import json
import random
from collections import Counter
from evaluate import R, estimate, dcg, table
from generate import DOMAINS, make_mission
from brainhr_plus.synthetic import gold_rerank_output
from brainhr_plus.evidence import apply_verifier
from brainhr_plus.scoring import ScoringConfig, final_score, rerank_score
from secondary import load_csv


def main():
    archive = {r["candidate"]: r for r in load_csv("interventions.csv")}
    cfg = ScoringConfig()
    totals = Counter()
    rows = []
    for i in range(30):
        mid = f"r5-eval-{i:02}"
        m = make_mission(mid, sorted(DOMAINS)[i % len(DOMAINS)], 25, 2026113205 + i, (4,5,6,7))
        refs = {c["candidate_id"]: c for c in m["candidates"]}
        order = sorted((cid for cid in refs if int(archive[cid]["eligible"])),
                       key=lambda cid: (-float(archive[cid]["full_score"]), cid))
        top = order[:15]
        scores_on, scores_off = {}, {}
        for cid in top:
            c = refs[cid]
            raw = gold_rerank_output(
                c, m["offer"], random.Random("native-verifier-control:" + cid))
            checked = apply_verifier(raw, c["cv_gold"], c["cv_text"])
            totals.update(shortlisted=1,discarded=len(checked.discarded),kept=len(checked.kept))
            def score(sections):
                r = rerank_score({s["section"]:s["score"] for s in sections}, cfg.rerank_weights)
                return final_score(float(archive[cid]["full_score"]),r,cfg.lam)
            scores_on[cid], scores_off[cid] = score(checked.sections), score(raw["sections"])
            totals["scores_changed"] += scores_on[cid] != scores_off[cid]
        def rank(scores):
            return sorted(top,key=lambda cid:(-scores[cid],cid))+order[15:]
        on,off = rank(scores_on),rank(scores_off)
        ideal = dcg(sorted([c["relevance"] for c in refs.values()],reverse=True)[:10])
        qual = {cid for cid,c in refs.items() if c["phi_gt"]}
        row = dict(mission=mid,eligible=len(order),shortlisted=len(top),positions_changed=sum(a!=b for a,b in zip(on,off)))
        for name, ranking in [("on",on),("off",off)]:
            row["ndcg10_"+name] = dcg([refs[cid]["relevance"] for cid in ranking[:10]]) / ideal
            row["qualified_recall10_"+name] = len(set(ranking[:10]) & qual)/len(qual)
        rows.append(row)
    table(R / "native_verifier_control_by_mission.csv",rows)
    summary = dict(totals)
    for k in ("ndcg10","qualified_recall10"):
        summary[k] = {mode:estimate([r[k+"_"+mode] for r in rows]) for mode in ("on","off")}
        summary[k]["on_minus_off"] = estimate([r[k+"_on"]-r[k+"_off"] for r in rows])
    summary["rank_positions_changed"] = sum(r["positions_changed"] for r in rows)
    (R / "native_verifier_control.json").write_text(json.dumps(summary,indent=2)+"\n")


if __name__ == "__main__":
    main()
