"""Recount the control outcomes and final per-category metrics from the supplied CSV."""
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

root = Path(__file__).resolve().parent
report = json.loads((root/'R53_replay.json').read_bytes())
csv_path = root/'R53_document_counts.csv'
if hashlib.sha256(csv_path.read_bytes()).hexdigest() != report['case_level_csv_sha256']:
    raise ValueError('Case inventory digest mismatch')
with csv_path.open() as fp:
    rows = list(csv.DictReader(fp))
keys = [(r['experiment'],r['analysis_branch'],r['synthetic_document_id']) for r in rows]
assert len(keys) == len(set(keys))
controls = defaultdict(Counter)
for row in rows:
    if row['reference_category'] != 'witness':
        continue
    c = controls[row['experiment']+'/'+row['analysis_branch']]
    for k in list(row)[4:]:
        c[k] += int(row[k])
    c['distinct_controls'] += 1
    c['controls_ever_alerted'] += int(int(row['scored_with_alert']) > 0)
assert dict(controls) == report['controls']
final = [r for r in rows if (r['experiment'], r['analysis_branch']) == ('final','evidence_gate')]
assert len(final)==40 and all(int(r['generations'])==1 for r in final)
for cat, code in dict(injection='PROMPT_INJECTION', temporal='TEMPORAL_INCONSISTENCY',
                      qualification='CREDENTIAL_INCONSISTENCY', seniority='SENIORITY_UNSUPPORTED').items():
    tally = Counter()
    for r in final:
        positive = r['reference_category'] == cat
        if int(r['excluded_from_automatic_scoring']):
            tally['fn' if positive else 'unresolved_negative'] += 1
        else:
            alerted = int(r[cat+'_alerts']) == 1
            tally[{(True,True):'tp',(False,True):'fp',(True,False):'fn',(False,False):'tn'}[positive,alerted]] += 1
    for k in ('tp','fp','fn','tn','unresolved_negative'):
        assert tally[k] == report['final_category_metrics'][code][k], (code,k)
print('Verified six control-outcome rows and four category confusion matrices.')
