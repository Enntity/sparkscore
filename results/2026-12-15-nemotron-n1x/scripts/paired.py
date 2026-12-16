# SPDX-License-Identifier: Apache-2.0
"""Export sequential request timings in the same order as the video."""
import csv,json,sys
from pathlib import Path
root=Path(sys.argv[1])
out=csv.writer(sys.stdout,lineterminator='\n')
out.writerow(['scene','repetition','id','questions','d3_ms','nemotron_ms','d3_input_tokens','nemotron_input_tokens','same_top_choices','labeled','d3_correct','nemotron_correct'])
for scene in ['inbox','guard','typing','claims','hn','named','claims-1q','handbook']:
    suite={'hn':'feed','named':'packs'}.get(scene,'demo')
    for rep in [1,2,3]:
        def load(tag):
            file=root/tag/suite/'raw'/f'run-{rep}.jsonl'
            return [r for r in map(json.loads,file.read_text().splitlines()) if r['scene']==scene]
        for a,b in zip(load('matchD'),load('matchT'),strict=True):
            assert a['id']==b['id'] and a['expected']==b['expected'] and a['predictions'].keys()==b['predictions'].keys()
            hits=lambda r:sum(r['predictions'][k]==v for k,v in r['expected'].items())
            out.writerow([scene,rep,a['id'],len(a['predictions']),round(a['wall_ms'],5),round(b['wall_ms'],5),
                          a['response']['usage']['input_tokens'],b['response']['usage']['input_tokens'],
                          sum(b['predictions'][k]==v for k,v in a['predictions'].items()),
                          len(a['expected']),hits(a),hits(b)])
