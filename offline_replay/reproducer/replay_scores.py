"""Replay the synthetic 3,000-candidate scoring comparison from published numeric features."""
import csv,json,math,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def read(path):return json.loads(path.read_text())
gold=read(ROOT.parent/'results/companion/r5_4_conformite.json')
rows=read(ROOT/'features/signaux_conformite.json')['evaluation']
def criterion(k,name):
    e,y,c=k['e'],k['y'],k['c_raw']
    if name=='submitted':return .4*e+.3*y+.3*c
    if name=='suggested':return .2*e+.35*y+.45*max(0,c)
    return max(e,y,max(0,c))
for arm in ('submitted','suggested','max_rule'):
    r=[(x['phi_gt'],x['years_ok'] and all(criterion(k,arm)>=.72 for k in x['criteria'])) for x in rows]
    count=sum(truth and not pred for truth,pred in r);den=sum(truth for truth,pred in r)
    assert gold['rules'][arm]['tau_0.72']['evaluation']['false_rejections']==f'{count}/{den}'
    print(arm,'false rejections',count,'/',den)
ms=read(ROOT/'features/signaux_normalisation.json')
g=read(ROOT.parent/'results/companion/r5_5_normalisation.json');w=g['parameters']['section_weights']
def score(r,new):
    raw={k:(0 if v is None else v) for k,v in r['raw'].items()}
    if new:
        den=sum(w[k] for k in r['requested'])
        base=max(0,min(1,sum(w[k]*max(0,raw[k]) for k in r['requested'])/den)) if den else 0
    else:base=sum(w[k]*raw[k] for k in w)
    bonus=sum(next((b for t,b in g['parameters']['bonus_bands'] if s>=t),0) for s in r['exp_scores'])
    total=base*.95**r['nice_missing']+(min(.15,bonus) if new else bonus)
    return min(1,total) if new else total
def dcg(grades):return sum((2**rel-1)/math.log2(i+2) for i,rel in enumerate(grades[:10]))
result=[];top_same=changes=0
for m in ms:
    items=m['rows'];elig=[r for r in items if r['phi']];ideal=dcg(sorted([r['relevance'] for r in items],reverse=True))
    ordered=[sorted(elig,key=lambda r:(-score(r,new),r['candidate_id'])) for new in (False,True)]
    idx=[[r['candidate_id'] for r in s] for s in ordered]
    top_same+=idx[0][:10]==idx[1][:10];changes+=sum(i!=j for i,j in zip(*idx))
    vals=[dcg([r['relevance'] for r in order])/ideal if ideal else 0 for order in ordered]
    result.append(dict(mission=m['mission_id'],pool=len(items),eligible=len(elig),submitted_ndcg10=vals[0],normalized_ndcg10=vals[1],top10_set_overlap=len(set(idx[0][:10])&set(idx[1][:10]))))
assert top_same==20 and changes==114
for name in ('submitted','normalized'):
    assert math.isclose(statistics.mean(r[name+'_ndcg10'] for r in result),g['ranking_vs_submitted'][name]['ndcg10_mean'])
print('Replayed 30 rankings: exact top ten retained on',top_same,'missions;',changes,'positions changed.')
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('--per-mission',type=Path);args=parser.parse_args()
    if args.per_mission:
        with args.per_mission.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=result[0]);writer.writeheader();writer.writerows(result)
