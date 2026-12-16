# SPDX-License-Identifier: Apache-2.0
"""Model isolated GEMMs using their matrix sizes and the measured N1X microbenchmarks."""
import json, sys, statistics, csv
from pathlib import Path
root = Path(sys.argv[1])
bw = max(float(line.split()[0]) for line in (root/'mem2').read_text().splitlines()[1:])
gemms = list(csv.reader((root/'peak.csv').open()))
peak = {str(4+4*i):max(float(r[-1]) for r in gemms if int(r[0])%2==i) for i in (0,1)}
print(f'Bandwidth {bw:.2f} GB/s. FP4 {peak["4"]:.1f}, FP8 {peak["8"]:.1f} TFLOP/s.')
print('pack,rows,wall_ms,projection_ms,est_projection_floor_ms,attention_ms,other_ms,projection_ratio')
for pack in ('nem','all4'):
    stages=list(map(json.loads,(root/f'stages_{pack}.jsonl').read_text().splitlines()))
    for row in map(json.loads,(root/f'sweep_{pack}.jsonl').read_text().splitlines()):
        rows=row['rows']
        entries=[s for s in stages if s['rows']==rows]
        proj=[s for s in entries if 'useful_tflops' in s]
        attn=next(s['ms'] for s in entries if s['op']=='attention')
        other=sum(s['ms'] for s in entries if s not in proj and s['op']!='attention')
        latency=sum(s['ms'] for s in proj)
        floor=sum(max(s['effective_gbs']/bw,s['useful_tflops']/peak[s['op'][-1]])*s['ms'] for s in proj)
        print(f"{pack},{rows},{row['median_ms']:.2f},{latency:.2f},{floor:.2f},{attn:.2f},{other:.2f},{floor/latency:.3f}")
