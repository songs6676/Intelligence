"""Paired fixed-policy test on unseen maps. Pushes and natural occlusion remain possible."""
from concurrent.futures import ProcessPoolExecutor
import json
import argparse
from exam import RUNS, run, aggregate, np


def pair(job):
    seed,stage,view,room=job
    version='01' if stage==20480 else '02'
    path=RUNS/f'warp{seed}balanceLong{version}'/view/f'policy_{stage*80:09}.npz'
    task=(path,room,view=='god',stage*80,'script',None,False)
    on=run(task)
    off=run(task,disable_tools=True)
    assert off['grab']==0 and off['lock']==0
    assert on['map']==off['map']==room
    return dict(seed=seed,stage=stage,view=view,room=room,on=on,off=off)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--episodes',type=int,choices=[20480,32768])
    p.add_argument('--seed',choices=[17,43],type=int)
    p.add_argument('--movie-cases',action='store_true',help='Replay both 32k examples separately from the 64-map test')
    p.add_argument('--workers',type=int,default=6)
    a=p.parse_args()
    dest=RUNS/'tool_check01'
    dest.mkdir(exist_ok=True)
    if a.movie_cases:
        results=[pair((17,32768,'local',room)) for room in (9027,9010)]
        (dest/'movie-cases.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
        return
    if a.episodes is None or a.seed is None:
        p.error('Provide --seed and --episodes for the 64-map test.')
    key=f'{a.episodes}-{a.seed}'
    results=[]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        jobs=[(a.seed,a.episodes,v,room) for v in ['local','god'] for room in range(16001,16065)]
        results=list(pool.map(pair,jobs,chunksize=2))
    (dest/f'{key}-rooms.json').write_text(json.dumps(results,allow_nan=False),encoding='utf-8')
    out={}
    for v in ['local','god']:
        chosen=[r for r in results if r['view']==v]
        diff=np.array([r['on']['hidden']-r['off']['hidden'] for r in chosen])
        interval=np.quantile(np.random.default_rng(1703).choice(diff,size=(10000,len(diff))).mean(1),[.025,.975])
        out[v]=dict(on=aggregate([r['on'] for r in chosen]),off=aggregate([r['off'] for r in chosen]),
                    delta=diff.mean(),interval=interval.tolist(),improved=int((diff>0).sum()),
                    worse=int((diff<0).sum()),unchanged=int((diff==0).sum()))
        print(key,v,'on',out[v]['on']['hidden'],'off',out[v]['off']['hidden'],'interval',interval,flush=True)
    (dest/f'{key}.json').write_text(json.dumps(out,indent=2,allow_nan=False),encoding='utf-8')


if __name__=='__main__':
    main()
