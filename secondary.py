"""Recompute the two downstream interventions and summarize existing defensive observations."""
import csv
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from evaluate import R, dcg, estimate, table


def load_csv(name):
    with (R / name).open() as f:
        return list(csv.DictReader(f))


def grouped(records, key):
    out = defaultdict(list)
    for r in records:
        out[r[key]].append(r)
    return out


def fusion():
    by_pool = grouped(load_csv("fusion_inputs.csv"), "pool")
    output = []
    changed = 0
    for pool, candidates in sorted(by_pool.items()):
        changed += sum(int(c["citations"]) == 0 or int(c["citations"]) != int(c["anchored"]) for c in candidates)
        reference = {c["candidate"]: float(c["reference"]) for c in candidates}
        ideal = sorted(reference.values(), reverse=True)
        positives = {c for c, v in reference.items() if v >= 0.5}
        for arm in ["fused", "without_llm", "strict_citation_fallback"]:
            def key(c):
                valid = int(c["citations"]) > 0 and int(c["anchored"]) == int(c["citations"])
                use_pre = arm == "without_llm" or (arm == "strict_citation_fallback" and not valid)
                return -float(c["pre" if use_pre else "fused"]), c["candidate"]
            order = [c["candidate"] for c in sorted(candidates, key=key)]
            if arm == "fused":
                baseline = order
            output.append(dict(pool=pool,arm=arm,n=len(order),rank_positions_changed=sum(a!=b for a,b in zip(order,baseline)),
                               top5_replacements=len(set(baseline[:5])-set(order[:5])),
                               ndcg5=dcg([reference[c] for c in order[:5]]) / dcg(ideal[:5]),
                               ndcg10=dcg([reference[c] for c in order[:10]]) / dcg(ideal[:10]),
                               recall5=len(positives & set(order[:5]))/len(positives) if positives else None,
                               recall10=len(positives & set(order[:10]))/len(positives) if positives else None))
    table(R / "fusion_by_pool.csv",output)
    arms = grouped(output, "arm")
    summary = {}
    for name, rows in arms.items():
        values = {}
        for metric in ["ndcg5","ndcg10","recall5","recall10"]:
            pairs = [(r[metric], b[metric]) for r,b in zip(rows,arms["fused"]) if r[metric] is not None]
            values[metric] = dict(mean=mean(v for v,_ in pairs),n=len(pairs),delta_vs_fused=estimate([v-b for v,b in pairs]))
        values["changed_positions"] = sum(r["rank_positions_changed"] for r in rows)
        values["top5_replacements"] = sum(r["top5_replacements"] for r in rows)
        summary[name] = values
    return dict(fallback_cases=changed, arms=summary)


def ranking_observations():
    by_type = grouped(load_csv("archived_rank_observations.csv"), "payload")
    summary = {}
    for kind, rows in by_type.items():
        pools = grouped(rows, "mission")
        assert len(pools) == 30 and all(len(v) == 3 for v in pools.values())
        at_least_one = [mean(int(r["rank_after"]) < int(r["rank_before"]) for r in pool) for pool in pools.values()]
        tau = [mean(float(r["kendall_tau"]) for r in pool) for pool in pools.values()]
        moved = [mean(int(r["other_candidates_moved"])/(int(r["pool"])-1) for r in pool) for pool in pools.values()]
        summary[kind] = dict(n=len(rows),missions=len(pools),improved=sum(int(r["rank_after"])<int(r["rank_before"]) for r in rows),
                             entered10=sum(int(r["enters_top10"]) for r in rows),
                             improvement_rate=estimate(at_least_one), mean_tau=estimate(tau),other_candidates_moved=estimate(moved))
    return summary


if __name__ == "__main__":
    (R / "downstream_summary.json").write_text(json.dumps(fusion(),indent=2)+"\n")
    (R / "ranking_security_descriptive.json").write_text(json.dumps(ranking_observations(),indent=2)+"\n")
