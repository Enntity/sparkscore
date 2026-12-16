# SPDX-License-Identifier: Apache-2.0
"""Compare an endpoint against the pinned BF16 reference, by name and option order."""
import json, math, statistics, sys, urllib.request
from pathlib import Path
home=Path(__file__).resolve().parent
def compare(endpoint, layout):
    requests=[json.loads(line) for line in (home/'oracle-mps.jsonl').read_text().splitlines()]
    stats=[]
    for item in requests:
        if item['layout']!=layout:continue
        req=item['request']
        data=json.dumps(dict(req,model="sparkscore-nemotron")).encode()
        call=urllib.request.Request(endpoint+"/v1/systemone",data,{"Content-type":"application/json"})
        with urllib.request.urlopen(call,timeout=300) as r:
            result=json.load(r)
        assert result["model"]=="sparkscore-nemotron"
        for (name,q),ps in zip(req["questions"].items(),item["probabilities"],strict=True):
            answer=result['answers'][name]
            if q['type']=='noul':
                qs=[1-answer['noul'],answer['noul']]
            else:
                opts=list(q["criteria"]) if q['type']=='choice' else list(map(str,range(len(q['criteria']))))
                qs=[answer["probabilities"][key] for key in opts]
            assert abs(sum(qs)-1)<1e-5 and min(qs)>=0
            kl=sum(p*math.log(p/max(v,1.e-30)) for p,v in zip(ps,qs,strict=True) if p)
            stats.append(dict(id=item['id'],name=name,layout=layout,reference=ps,candidate=qs,kl=kl,
                              match=ps.index(max(ps))==qs.index(max(qs))))
            print(json.dumps(stats[-1]),flush=True)
    print('agreement',sum(x['match'] for x in stats),'of',len(stats),'mean KL',statistics.mean(x['kl'] for x in stats),file=sys.stderr)
if __name__=='__main__':compare(*sys.argv[1:])
