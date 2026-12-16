# SPDX-License-Identifier: Apache-2.0
"""Run from /opt/sparkscore inside the test image with PYTHONPATH=. and the pack mounted."""
import sys, time, statistics, json, math
from pathlib import Path
from tools.sparkscore.nemotron import Backend

engine=Backend(Path(sys.argv[1]))
for rows in [96,160,288,640,1024,1472,2048,4128]:
    tokens=[1001+x%400 for x in range(rows-1)]+[100]
    p,_=engine.score([],[tokens],[[1065,1066]])
    times=[]
    for rep in range(5):
        t=time.perf_counter()
        q,_=engine.score([],[tokens],[[1065,1066]])
        times.append(1000*(time.perf_counter()-t))
        assert q==p and all(math.isfinite(v) for v in q[0])
    print(json.dumps(dict(rows=rows,repetitions_ms=times,median_ms=statistics.median(times),probs=p)),flush=True)
