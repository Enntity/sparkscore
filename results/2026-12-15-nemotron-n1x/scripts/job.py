# SPDX-License-Identifier: Apache-2.0
"""Bounded test run with a private server on loopback and guaranteed teardown."""
import json, os, sys, socket, subprocess as sp, time, urllib.request, fcntl
from pathlib import Path
root=Path.cwd()
py=sys.executable
lock=open('.bench-lock','a')
fcntl.flock(lock,fcntl.LOCK_EX)
with socket.socket() as probe:
    probe.setsockopt(socket.SOL_SOCKET,socket.SO_REUSEADDR,1)
    probe.bind(('127.0.0.1',18516))
kind, tag, *steps=sys.argv[1:]
nem=kind!='d3'
url="http://127.0.0.1:18516"
model='sparkscore-nemotron' if nem else 'sparkscore-d3'
log=root/'logs'/tag
log.mkdir(exist_ok=False)
layout='throughput' if kind.startswith('throughput') else 'accuracy'
pack=os.getenv('PACK','cache/nem')
if nem:
    cmd=[py,'-m','tools.sparkscore.nemotron','--model',pack,'--port','18516','--layout',layout,'--packs',os.getenv('PACKS','0')]
else:
    cmd=['glitter','serve-sparkscore','--host','127.0.0.1','--model','cache/d3pack','--port','18516','--model-id',model,'--temperature','choice=1.636,noul=2.366,score=1.588','--precision','w4a4','--packs','8','--max-tokens','16384','--max-branches','128','--max-concurrent','16','--quiet']
(log/'cmd.json').write_text(json.dumps(cmd))
def run(outfile,*args,cwd=root):
    print(outfile,flush=True)
    with (log/outfile).open('w') as out:
        sp.run([str(a) for a in args],cwd=cwd,stdout=out,check=True)
t=time.monotonic()
with (log/'server.log').open('w') as server:
    p=sp.Popen(cmd,stdout=server,stderr=sp.STDOUT)
    try:
        while True:
            if p.poll() is not None:raise RuntimeError((log/'server.log').read_text()[-1250:])
            if time.monotonic()-t>140:raise TimeoutError('boot')
            try:
                with urllib.request.urlopen(url+'/health',timeout=1) as r:
                    if r.status==200:break
            except OSError:time.sleep(.05)
        print('ready',time.monotonic()-t,flush=True)
        for step in steps:
            if step=='install':
                run('install.log',py,'src/install/smoke.py',url,model)
            elif step=='original':
                with (log/'original.log').open('w') as out:
                    res=sp.run([py,'original.py',url,model],stdout=out,stderr=sp.STDOUT)
                    print('original',res.returncode,flush=True)
            elif step=='ref':
                run('ref.jsonl',py,'compare_oracle.py',url,layout)
            elif step=='smoke':
                run('smoke.log',py,'-m','tools.sparkscore.bench.run','smoke','--endpoint',url,'--model',model,'--out',log/'smoke')
            elif step.startswith('jev'):
                run(step+'.log',py,'-m','tools.sparkscore.bench.run','jevbench','--endpoint',url,'--model',model,'--out',log/step,'--harness',root/'jevbench','--python',py)
            elif step in ('short','demo','named','inline','extra','feed','packs'):
                scenes={'short':['inbox','guard','typing','claims-1q','claims'],'inline':['handbook'],'named':['named'],'demo':['inbox','guard','typing','claims-1q','claims','handbook'],'extra':['hn','village'],'feed':['hn'],'packs':['named']}[step]
                run(step+'.log',py,'-m','tools.sparkscore.bench.demos','--endpoint',url,'--model',model,'--out',log/step,'--cases','extra.jsonl' if step=='extra' else 'feed.jsonl' if step=='feed' else 'demo.jsonl','--handbook','src/demo/acme-handbook.md','--repeat','1' if step in ('named','short') else '3','--scenes',*scenes)
                print((log/(step+'.log')).read_text()[-420:],flush=True)
            elif step=='isolate':
                run('isolation.json',py,'isolate.py',url,model)
            elif step=='check':
                run('check.json',py,'checks.py',url,model)
            else:raise ValueError(step)
    finally:
        p.terminate()
        try:p.wait(timeout=8)
        except sp.TimeoutExpired:p.kill();p.wait()
