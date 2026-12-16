# SPDX-License-Identifier: Apache-2.0
"""Probe the 256-row tile boundary using the same deterministic read generator as sweep.py."""
import json, sys, time, statistics
from pathlib import Path
from tools.sparkscore.nemotron import Backend
model=Backend(Path(sys.argv[1]))
for m in [144,160,192,240,256,272,288,304,320,368,384,400,512,640]:
    ids=[1001+i%400 for i in range(m-1)]+[100]
    def run():
        return model.score([],[ids],[[1065,1066]])[0][0]
    p=run()
    durations=[]
    for _ in range(7):
        t=time.monotonic()
        assert p==run()
        durations.append((time.monotonic()-t)*1e3)
    print(json.dumps(dict(rows=m,probs=p,median_ms=statistics.median(durations),repetitions_ms=durations)),flush=True)
