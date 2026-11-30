"""Re-evaluate raw synthetic Extract generations and verify aggregate call logs offline."""
import csv,hashlib,importlib.util,json,math,statistics
from pathlib import Path
ROOT=Path(__file__).resolve().parent
for name,digest in json.loads((ROOT/'EXECUTED_CODE_HASHES.json').read_text()).items():
    assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==digest,name
path=ROOT/'engine/studies/qlora_nf4_reproduction_20261106/evaluation/fusion_reelle_ia/evaluer_quatre_roles.py'
spec=importlib.util.spec_from_file_location('archived',path)
e=importlib.util.module_from_spec(spec);spec.loader.exec_module(e)
e.verifier_gel(path.with_name('GEL_SHA256.txt'))
rows=[json.loads(l) for l in (ROOT/'vision75.jsonl').open()]
for arm in ('base','affine'):
    sums=[0,0,0];subset=[r for r in rows if r['arm']==arm]
    assert len({r['index'] for r in subset})==len(subset)==75
    for r in subset:
        obj,_=e.analyser(r['output'])
        _,ok=e._commun_forme('extract',obj,r['finish'],e.NON_FOURNI)
        c=e.contributions_extract({'reference':r['reference'],'source_id':'vision_1000'},{},obj,ok)
        for i,k in enumerate(('feuilles_vp','feuilles_pred','feuilles_ref')):sums[i]+=c[k]
    f1=2*sums[0]/sum(sums[1:]);print('Vision Extract',arm,len(subset),f1)
    assert math.isclose(f1,{'base':0,'affine':.9962323390894819}[arm])
data=ROOT.parent/'results'
with (data/'call_ledger.csv').open(encoding='utf-8-sig') as f:ledger=list(csv.DictReader(f))
with (data/'inference_by_role.csv').open(encoding='utf-8-sig') as f:
    for row in csv.DictReader(f):
        grp=[r for r in ledger if r['arm']==row['arm'] and row['role'] in ('all',r['role'])]
        lat=[float(r['seconds']) for r in grp]
        assert len(grp)==int(row['n']) and math.isclose(statistics.mean(lat),float(row['mean_s'])) and math.isclose(e.quantile(lat,.95),float(row['p95_s']))
        for key in ('usable','json_strict','citations','grounded','input_tokens','output_tokens'):assert sum(int(r[key]) for r in grp)==int(row[key])
print('Model code hashes, frozen evaluator, 150 synthetic generations and 776 call records verified.')
