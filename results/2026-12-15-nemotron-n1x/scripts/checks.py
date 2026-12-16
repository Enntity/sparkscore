# SPDX-License-Identifier: Apache-2.0
import sys,json,concurrent.futures,urllib.request,math
url,model=sys.argv[1:]
def send(r):
    req=urllib.request.Request(url+'/v1/systemone',json.dumps(dict(model=model,state=r['state'],questions=r['questions'])).encode(),{'content-type':'application/json'})
    with urllib.request.urlopen(req,timeout=240) as resp:
        return json.load(resp)['answers']
def flat(a):
    return [v for k in a for v in (a[k]['probabilities'].values() if 'probabilities' in a[k] else [a[k]['noul']])]
def delta(a,b):
    return max(abs(x-y) for x,y in zip(flat(a),flat(b),strict=True))
demo={r['id']:r for r in map(json.loads,open('demo.jsonl'))}
items=[demo['inbox-0'],demo['guard-4'],demo['typing-1'],demo['claims-0']]
refs=[send(r) for r in items]
for r,a in zip(items,refs):
    split={}
    for name,q in r['questions'].items():
        split.update(send(dict(r,questions={name:q})))
    print(json.dumps(dict(case=r['id'],solo=delta(a,split),repeat=delta(a,send(r)))),flush=True)
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
    for name,batch in [('same',items[:1]*8),('mixed',items*2)]:
        res=list(pool.map(send,batch))
        print(json.dumps(dict(case=name,concurrent=[delta(a,refs[items.index(r)]) for a,r in zip(res,batch)])),flush=True)
