"""Recalculate all nine calibration-only choices from the published candidate scores."""
import csv
import json
from collections import defaultdict
from statistics import mean
from generate import ROOT

def main():
    result_dir=ROOT/"results"
    protocol=json.loads((result_dir/"protocol.json").read_text())
    saved=json.loads((result_dir/"calibrated.json").read_text())
    pools=defaultdict(list)
    with (result_dir/"numeric_scores.csv").open() as f:
        for r in csv.DictReader(f):
            if r["split"]=="cal":
                pools[r["mission"]].append(r)
    assert len(pools)==30 and all(len(rows)==25 for rows in pools.values())
    grid=[]
    for k in protocol["K"]:
        for scale in protocol["bonus_scale"]:
            scores=[]
            for rows in pools.values():
                positive={r["candidate"] for r in rows if float(r["grade"])>=3}
                def key(r):
                    score=min(1.,float(r["penalized_score"])+scale*float(r["experience_bonus"]))
                    return -score,r["candidate"]
                ranked=sorted((r for r in rows if int(r["phi"])),key=key)
                selected={r["candidate"] for r in ranked[:k]}
                denom=len(positive)+len(selected)
                scores.append(2*len(positive&selected)/denom if denom else 0.)
            grid.append(dict(k=k,bonus_scale=scale,calibration_f1=mean(scores)))
    assert grid==saved["grid"] and min(grid,key=lambda r:(-r["calibration_f1"],r["k"],r["bonus_scale"]))==saved["best"]
    print("Verified all nine calibration cells and the frozen choice.")

if __name__=="__main__":
    main()
