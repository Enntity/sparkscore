# SPDX-License-Identifier: Apache-2.0
"""Summarize per-pass profile emitted on stderr by SPARKSCORE_NEMOTRON_PROFILE=1."""
import json,sys,statistics,collections
dims={'qkv':(4096,6144),'out':(4096,4096),'gu':(4096,28672),'down':(14336,4096)}
passes=collections.defaultdict(list)
for line in sys.stdin:
    if not line.startswith('nemotron-stage,'): continue
    _,actual,m,i,op,ms=line.strip().split(',')
    actual,m,i,ms=int(actual),int(m),int(i),float(ms)
    if i==1:
        run=collections.defaultdict(float)
        count=collections.Counter()
        passes[actual].append((m,run,count))
    run[op]+=ms
    count[op]+=1
for actual, samples in passes.items():
    if len(samples)<2: continue
    # One warmup per shape.
    m,run,count=samples[-1]
    for op in run:
        ms=statistics.median(r[op] for _,r,_ in samples[1:])
        result=dict(rows=actual,op=op,ms=ms,calls=count[op])
        if op[:-1] in dims:
            k,n=dims[op[:-1]]
            mult=9/16 if op[-1]=='4' else 1
            result.update(useful_tflops=2*actual*k*n*count[op]/ms/1e9,
                          effective_gbs=(mult*(k*n+m*k)+2*m*n)*count[op]/ms/1e6)
        print(json.dumps(result))
