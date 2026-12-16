# SPDX-License-Identifier: Apache-2.0
"""Native row, candidate and branch boundary checks. No HTTP parsing."""
from pathlib import Path
import math,json,time
from tools.sparkscore.nemotron import Backend
model=Backend(Path('cache/nem'))
def run(prefix, lengths, n):
    branches=[[1001+i%257]*(m-1)+[100] for i,m in enumerate(lengths)]
    start=time.perf_counter()
    probs,count=model.score([1002]*prefix,branches,[list(range(n)) for _ in lengths])
    assert len(probs)==len(branches)
    assert all(len(p)==n and abs(sum(p)-1)<1e-6 and all(math.isfinite(x) and x>=0 for x in p) for p in probs)
    print(json.dumps(dict(prefix=prefix,lengths=lengths,options=n,passes=count,wall=time.perf_counter()-start,
                          first=probs[0][:3],last=probs[-1][:3])),flush=True)
    return probs,count
assert run(1,[1]*256,4)[1]==1
assert run(3,[29,30,31,32,33],255)[1]==2
for prefix in (0,31,32,33,66):
    lengths=[35,32,31,33,122,123,128,15,16,17]
    a,_=run(prefix,lengths,4)
    b,_=run(prefix,lengths[:1],4)
    assert a[0]==b[0]
assert run(32,[128]*255+[96],2)[1]==1
assert run(32,[128]*256,2)[1]==2
assert run(0,[32768],2)[1]==1
