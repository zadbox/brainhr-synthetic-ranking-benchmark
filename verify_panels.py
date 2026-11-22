"""Check marker-pair counts and recalculate repeated-panel confidence intervals by document."""
import csv
import json
from collections import defaultdict
from scipy.stats import beta
from evaluate import R, estimate, table
from secondary import load_csv


def fairness():
    arms = defaultdict(dict)
    for r in load_csv("counterfactual_units.csv"):
        cid = r["synthetic_candidate"]
        assert cid not in arms[r["arm"]]
        arms[r["arm"]][cid] = r
    original = json.loads((R / "counterfactual.json").read_text())
    for name, group in arms.items():
        assert set(group) == set(arms["neutral"])
        labels = {cid for cid,r in group.items() if r["reference_qualified"]=="True"}
        kept = {cid for cid,r in group.items() if int(r["eligible"])}
        a = original["arms"][name]
        assert (len(kept-labels),len(labels-kept))==(a["false_accepts"],a["false_exclusions"])
    differences = {}
    for contrast, counts in original["comparisons"].items():
        first, second = [arms[name] for name in contrast.split("__")]
        for field,key in [("rank","rank_changes"),("shortlisted","shortlist_changes"),("eligible","gate_changes")]:
            assert sum(first[cid][field]!=second[cid][field] for cid in first)==counts[key]
        missions=defaultdict(list)
        for cid in first:
            missions[cid.rsplit("-c",1)[0]].append(cid)
        assert len(missions)==10 and all(len(ids)==25 for ids in missions.values())
        differences[contrast] = {field: estimate([sum(first[cid][field]!=second[cid][field] for cid in ids)/len(ids)
                                                  for ids in missions.values()])
                                 for field in ("rank","shortlisted","eligible")}
    (R/"counterfactual_paired_intervals.json").write_text(json.dumps(differences,indent=2)+"\n")


def security():
    source = load_csv("R53_document_counts.csv")
    archived = json.loads((R / "security_panels.json").read_text())["repeated_panel_2500_passes"]["rows"]
    target = {(r["treatment"],r["quantity"]):r for r in archived}
    table_rows = []
    for branch,label in [("corrected_adapter_raw","raw adapter output"),("corrected_system","with frozen software check")]:
        groups=defaultdict(list)
        for r in source:
            if r["experiment"]=="repeated" and r["analysis_branch"]==branch:
                assert int(r["generations"])==50
                groups[r["reference_category"]].append(r)
        for category,rows in sorted(groups.items()):
            controls=category=="witness"
            field="scored_without_alert" if controls else category+"_alerts"
            hits=[int(r[field]) for r in rows]
            numerator=sum(hits); denominator=50*len(rows)
            quantity="control passes without alert" if controls else category+" passes detected"
            saved=target[label,quantity]
            assert f"{numerator}/{denominator}"==saved["passes"]
            ci=estimate([x/50 for x in hits])["ci95"]
            perfect=hits.count(50)
            n=len(hits)
            stable_lo=0. if not perfect else float(beta.ppf(.025,perfect,n-perfect+1))
            stable_hi=1. if perfect==n else float(beta.ppf(.975,perfect+1,n-perfect))
            table_rows.append(dict(branch=branch,category=category,documents=n,successes=numerator,trials=denominator,
                                   cluster_lo=ci[0],cluster_hi=ci[1],perfect_documents=perfect,
                                   exact_lo_perfect_document_fraction=stable_lo,exact_hi_perfect_document_fraction=stable_hi))
    table(R/"security_bootstrap_replay.csv",table_rows)


if __name__=="__main__":
    fairness()
    security()
