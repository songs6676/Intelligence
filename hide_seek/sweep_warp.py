"""Time online self-play and keep only complete policies within a training budget."""
import os
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import gc
import json
from pathlib import Path
import time
import numpy as np


def trial(dest,n,seed,seconds,minimum,matched=0):
    from subgames import Bank
    from warp_rollout import WarpSampler, WarpWorlds
    from recurrent import Model, torch
    from ppo import optimizer, update
    torch.manual_seed(seed)
    model=Model().cuda()
    opt=optimizer(model)
    rng=torch.Generator(device='cuda').manual_seed(seed)
    sampler=WarpSampler(model,False,n)
    rows=[]
    elapsed=0.
    saved=0
    path=dest/f'{seed}-{n}'
    path.mkdir()
    curriculum='subgame' if matched else 'random'
    with WarpWorlds(n,curriculum,[],True) as w:
        torch.cuda.synchronize()
        while (len(rows)*n<matched if matched else elapsed < seconds or len(rows)<minimum):
            first=(1+seed)*1000000+len(rows)*n
            start=time.perf_counter()
            w.begin_batch()
            retry=bool(matched and len(rows)%2)
            starts=None
            if retry:
                data,starts,_=bank.collect(sampler,w.training,first)
                del bank
            else:
                bank=Bank(curriculum) if matched else None
                data,_,_=sampler.collect(w,range(first,first+n),bank=bank)
            torch.cuda.synchronize()
            mid=time.perf_counter()
            result=update(model,opt,data,False,rng,1024,starts=starts,bank=None if retry else bank)
            del data,starts
            w.finish_batch()
            torch.cuda.synchronize()
            stop=time.perf_counter()
            elapsed+=stop-start
            rows.append(dict(rollout=mid-start,update=stop-mid,seconds=elapsed,
                             rate=n/(stop-start),kl=result['approx_kl']))
            if (len(rows)*n==matched if matched else elapsed<=seconds):
                saved=len(rows)
                np.savez(path/'policy.npz',**{k:v.cpu().numpy() for k,v in model.state_dict().items()
                          if k.startswith(('actor.','probe.'))})
            print(seed,n,len(rows),round(elapsed,2),round(rows[-1]['rate'],2),flush=True)
    report=dict(seed=seed,worlds=n,seconds=None if matched else seconds,mini_chunks=1024,
                device=torch.cuda.get_device_name(0),matched=matched,
                curriculum=curriculum,variant='local',batches=rows,completed=saved,episodes=saved*n,
                used=rows[saved-1]['seconds'] if saved else 0)
    (path/'time.json').write_text(json.dumps(report,indent=2,allow_nan=False))


def evaluate(dest,first,count,workers,confirm):
    from concurrent.futures import ProcessPoolExecutor
    import csv
    from exam import aggregate,run
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for p in sorted(dest.glob('*/time.json')):
            report=json.loads(p.read_text())
            if not report['completed']:
                continue
            jobs=[(p.parent/'policy.npz',i,False,report['episodes']*80,'script',None,False)
                  for i in range(first,first+count)]
            rows=list(pool.map(run,jobs))
            summary=dict(first=first,count=count,**aggregate(rows))
            label='confirm' if confirm else 'test'
            with (p.parent/(label+'.csv')).open('w',newline='') as out:
                w=csv.DictWriter(out,fieldnames=rows[0].keys())
                w.writeheader()
                w.writerows(rows)
            (p.parent/(label+'.json')).write_text(json.dumps(summary,indent=2,allow_nan=False))
            print(p.parent.name,summary['hidden'],summary['macro_f1'],flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('dest',type=Path)
    p.add_argument('--sizes',type=int,nargs='+',default=[1024,4096,512,2048,3072])
    p.add_argument('--seeds',type=int,nargs='+',default=[17,43])
    p.add_argument('--seconds',type=float,default=22.)
    p.add_argument('--subgame-equivalents',type=int,default=0,
                   help='Instead of timed random self-play, train subgames for this many 80-step units')
    p.add_argument('--minimum',type=int,default=2)
    p.add_argument('--eval',action='store_true')
    p.add_argument('--confirm',action='store_true',help='Record a separate test set without touching the pilot')
    p.add_argument('--first-map',type=int,default=11001)
    p.add_argument('--maps',type=int,default=32)
    p.add_argument('--workers',type=int,default=8)
    a=p.parse_args()
    if min(a.minimum,a.maps,a.workers,*a.sizes)<1 or a.seconds<0:
        p.error('Expected positive dimensions and a non-negative time budget')
    if a.subgame_equivalents<0 or any(a.subgame_equivalents%(2*n) for n in a.sizes):
        p.error('Subgame training needs complete pairs of rollout batches for every size')
    if a.eval:
        evaluate(a.dest,a.first_map,a.maps,a.workers,a.confirm)
    else:
        from recurrent import torch
        torch.set_num_threads(1)
        a.dest.mkdir(parents=True,exist_ok=True)
        for j,s in enumerate(a.seeds):
            for n in a.sizes[::(-1 if j%2 else 1)]:
                trial(a.dest,n,s,a.seconds,a.minimum,a.subgame_equivalents)
                gc.collect()
                torch.cuda.empty_cache()
