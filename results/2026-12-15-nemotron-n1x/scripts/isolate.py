# SPDX-License-Identifier: Apache-2.0
import json,sys,urllib.request,concurrent.futures
url,model=sys.argv[1:]
prompts=["The secret color is "+c+"." for c in ('red','blue')]
def send(doc):
    payload=dict(state="Pick the secret color.",model=model,questions={"color":dict(type="choice",instructions="Which color is the secret?",criteria={"red":"Red","blue":"Blue"})})
    if doc is not None:payload['knowledge']=doc
    req=urllib.request.Request(url+'/v1/systemone',json.dumps(payload).encode(),{'Content-Type':'application/json'})
    with urllib.request.urlopen(req,timeout=40) as r:
        item=json.load(r)['answers']['color']
        timing=r.headers['Server-Timing']
    return dict(answer=item,timing=timing)
a,b=prompts
initial=[send(doc) for doc in (a,a,None,a,b,b,a)]
expected=['built','held',None,'held','built','held','built']
assert all((f'pack;desc={v}' in r['timing'] if v else 'pack;desc' not in r['timing']) for r,v in zip(initial,expected))
refs={a:initial[0]['answer'],b:initial[4]['answer'],None:initial[2]['answer']}
assert refs[a]['choice']=='red' and refs[b]['choice']=='blue'
assert all(initial[i]['answer']==refs[a] for i in [1,3,6])
docs=[a,b,None,a,b,b,a,None]*2
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
    replies=list(pool.map(send,docs))
assert all(r['answer']==refs[d] for r,d in zip(replies,docs))
print(json.dumps(dict(initial=initial,docs=docs,replies=replies)))
