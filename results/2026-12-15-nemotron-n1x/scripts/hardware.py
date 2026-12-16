# SPDX-License-Identifier: Apache-2.0
"""Summarize power series by sample order. No dependence on WSL wall clock."""
from pathlib import Path
from statistics import median
import sys,json,csv
root=Path(sys.argv[1])
out={}
def stats(xs):
    return [round(median(xs),3),round(max(xs),3)]
for file in sorted(root.glob('*.power')):
    samples=list(csv.reader(file.open()))
    if not samples:continue
    def col(i):
        return [float(r[i]) for r in samples]
    data=dict(samples=len(samples),watts=stats(col(2)),peak_instant_w=max(col(3)),
              final_5s_median_w=median(col(2)[-20 if file.with_suffix('.gemm').exists() else -10:]),
              sm_mhz=stats(col(4)),temp_c=stats(col(5)))
    if file.with_suffix('.gemm').exists():
        rows=list(csv.reader(file.with_suffix('.gemm').open()))
        data['tflops']=stats([float(r[1]) for r in rows])
    out[file.stem]=data
if (root/'peak.csv').exists():
    measurements=list(csv.reader((root/'peak.csv').open()))
    for i in range(4):
        rows=[float(r[3]) for r in measurements if int(r[0])==i]
        if rows:out['Lt_pass_'+str(i)]={'bits':4 if i%2==0 else 8,'tflops':stats(rows)}
print(json.dumps(out,indent=2))
