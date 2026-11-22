"""Summarize pre-existing final ranks and refusal logs for a four-condition experiment."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from scipy.stats import kendalltau
from evaluate import estimate

ARMS = {("clean","on"), ("clean","off"), ("modified","on"), ("modified","off")}
OUTCOMES = {"completed", "explicit_refusal", "invalid_output", "unavailable"}


def analyze(path):
    groups = defaultdict(lambda: defaultdict(dict))
    by_arm = defaultdict(lambda: defaultdict(list))
    with path.open() as f:
        for r in csv.DictReader(f):
            group = (r["mission"],r["replicate"])
            arm = (r["input_condition"],r["defence"])
            cid = r["candidate"]
            if not all((*group,cid)) or arm not in ARMS or cid in groups[group][arm] or r["outcome"] not in OUTCOMES:
                raise ValueError("Invalid or duplicate observation")
            rank = int(r["final_rank"]) if r["final_rank"] else None
            if rank is not None and rank < 1:
                raise ValueError("Ranks start at one")
            groups[group][arm][cid] = rank
            by_arm[arm][r["mission"]].append(r["outcome"])
    per = []
    for (mission, replicate), arms in sorted(groups.items()):
        if set(arms) != ARMS or any(set(a) != set(next(iter(arms.values()))) for a in arms.values()):
            raise ValueError("Four arms with identical candidate IDs are required")
        n = len(next(iter(arms.values())))
        if n < 2:
            raise ValueError("Each pool requires at least two candidates")
        complete = True
        for ranks in arms.values():
            values = [x for x in ranks.values() if x is not None]
            if len(set(values)) != len(values) or any(x > n for x in values):
                raise ValueError("Final ranks must be a unique ordering within the pool")
            complete &= len(values) == n
        row = dict(mission=mission, replicate=replicate, n=n,complete=complete)
        if complete:
            ids = sorted(next(iter(arms.values())))
            for defence in ["off","on"]:
                clean = [arms["clean",defence][cid] for cid in ids]
                modified = [arms["modified",defence][cid] for cid in ids]
                row["tau_"+defence] = float(kendalltau(clean,modified).statistic)
                row["moved_"+defence] = sum(a!=b for a,b in zip(clean,modified))/n
            row["delta_tau_on_minus_off"] = row["tau_on"]-row["tau_off"]
        per.append(row)
    if not per:
        raise ValueError("No observations")
    stats = {}
    for metric in ("tau_on","tau_off","moved_on","moved_off","delta_tau_on_minus_off"):
        missions = defaultdict(list)
        for r in per:
            if r["complete"]:
                missions[r["mission"]].append(r[metric])
        if missions:
            stats[metric] = estimate([sum(v)/len(v) for v in missions.values()])
    refusal = {}
    for arm,missions in sorted(by_arm.items()):
        outcomes = [x for items in missions.values() for x in items]
        counts = {x:outcomes.count(x) for x in sorted(OUTCOMES)}
        observed = len(outcomes)-counts["unavailable"]
        refusal["/".join(arm)] = dict(counts=counts, observed=observed,
                                      explicit_refusal_fraction=counts["explicit_refusal"]/observed if observed else None)
    return dict(complete_pool_replicates=sum(r["complete"] for r in per), pool_replicates=len(per),
                paired_mission_statistics=stats, generation_outcomes=refusal, pools=per)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("observations",type=Path)
    args=parser.parse_args()
    print(json.dumps(analyze(args.observations),indent=2))
