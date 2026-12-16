# SPDX-License-Identifier: Apache-2.0
"""Summarize every repetition. Run with the path to logs/ or extracted raw/."""
from pathlib import Path
import json, statistics, math, sys
from collections import defaultdict
root=Path(sys.argv[1])
def read(p):
    return json.loads(p.read_text())
def lines(p):
    return [json.loads(x) for x in p.read_text().splitlines()]
def ms(rs):
    a=sorted(r["wall_ms"] for r in rs)
    return round(statistics.median(a),3),round(a[math.ceil(len(a)*.95)-1],3)
def demos(tag):
    groups=defaultdict(list)
    for test in ('demo','extra','named','short','feed','packs'):
        for file in sorted((root/tag/test/'raw').glob('run-*.jsonl')):
            cases=defaultdict(list)
            for rec in lines(file):
                cases['hn288' if test=='feed' else rec['scene']].append(rec)
            for scene,rs in cases.items():
                groups[scene].append(rs)
    return groups
def predictions(records):
    return {(r["id"],k):v for r in records for k,v in r["predictions"].items()}
def summarize(tag):
    stats={}
    for scene,reps in demos(tag).items():
        rs=sum(reps,[])
        primary=predictions(reps[0])
        hits=[r['predictions'][k]==v for r in reps[0] for k,v in r['expected'].items()]
        ref=reference.get(scene)
        if ref:
            assert primary.keys()==ref.keys()
        stats[scene]=dict(requests_per_rep=len(reps[0]),questions_per_rep=len(primary),
                          median_p95_per_rep_ms=[ms(rep) for rep in reps],pooled_ms=ms(rs),
                          labeled=[sum(hits),len(hits)],stable=all(predictions(rep)==primary for rep in reps),
                          matches_d3=sum(v==ref[k] for k,v in primary.items()) if ref else None,
                          median_input_tokens=statistics.median(r["response"]["usage"]["input_tokens"] for r in rs))
    for test in ('jev1','smoke'):
        file=root/tag/test/'raw'/'summary.json'
        if not file.is_file():continue
        j=read(file)
        if test=='jev1':
            assert j['complete'] and j['coverage']==1 and j['calibration_n']==231
            assert read(file.with_name('public-export.json'))['dataset_hash']=='dc3995d8ae1e2fc8e81ce38431add509eb8bb39b85aadfd0c7c32079382dde51'
            byid={r['task_id']:r['correct'] for r in lines(file.with_name('results.jsonl'))}
            assert byid.keys()==baseline.keys()
            stats[test]=dict(correct=sum(byid.values()),total=len(byid),brier=j['brier_mean'],ece=j['ece']['ece'],
                             gains=sum(v and not baseline[k] for k,v in byid.items()),
                             losses=sum(not v and baseline[k] for k,v in byid.items()),
                             median_p95_ms=[round(j['latency'][k]*1000,3) for k in ('p50_s','p95_s')])
        else:
            assert j['answered']==j['decisions']==30 and not j['failures']
            stats[test]=dict(correct=round(j['accuracy']*30),total=30,brier=j['brier'])
    if (root/tag/'ref.jsonl').is_file():
        refs=lines(root/tag/'ref.jsonl')
        stats['reference']=[sum(r['match'] for r in refs),len(refs),statistics.mean(r['kl'] for r in refs)]
    return stats

reference={scene:predictions(reps[0]) for name in ('base','base2','perfD','matchD') for scene,reps in demos(name).items()}
baseline={r['task_id']:r['correct'] for r in lines(root/'base/jev1/raw/results.jsonl')}
out={}
for d in sorted(root.iterdir()):
    if d.is_dir():
        value=summarize(d.name)
        if value:out[d.name]=value
print(json.dumps(out,indent=2))
