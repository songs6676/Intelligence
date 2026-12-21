"""Run the local and full-information experiments with the same maps and initial weights."""
import argparse
from collections import Counter
import os
import re
import time
from pathlib import Path

# Windows spawn imports this module in every simulation process. Keep torch out of them.
for key in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[key] = '1'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run', default='quadrant17')
    p.add_argument('--seed', type=int, default=17)
    p.add_argument('--device', choices=('auto','cpu','cuda'), default='auto')
    p.add_argument('--workers', type=int, default=16)
    p.add_argument('--backend', choices=('cpu','warp'), default='cpu',help='Environment simulator')
    p.add_argument('--worlds', type=int, help='CUDA environments for --backend warp')
    p.add_argument('--room-supervision',action='store_true',help=argparse.SUPPRESS)
    p.add_argument('--random-teams',action=argparse.BooleanOptionalAction,default=None,
                   help='Shuffle 1v1, 1v2, 2v1 and 2v2 across worlds (default for rooms)')
    p.add_argument('--map-kind', choices=('quadrant','rooms'), default='quadrant',
                   help='Fixed corner room or random connected rooms')
    p.add_argument('--curriculum', choices=('random','balance','subgame','uniform'), default='random',
                   help='Subgame and uniform alternate fresh games with 80 steps of continuations')
    p.add_argument('--deterministic-physics', action='store_true',
                   help='Experimental MJWarp ordering flags. Slower and not bit-exact on this GPU')
    p.add_argument('--mini-chunks', type=int, default=256,help='10-step sequences per PPO mini-batch')
    p.add_argument('--cpu-threads', type=int, default=6, help='Learner threads with --device cpu')
    p.add_argument('--episodes', type=int, default=4096, help='Total per arm, including resumed episodes')
    p.add_argument('--every', type=int, default=512)
    p.add_argument('--variant', choices=('both','local','god'), default='both')
    p.add_argument('--resume', type=Path, help='Previous run directory. Output must be new.')
    p.add_argument('--benchmark', type=int, default=0, help='Timed batches after warmup, no files')
    p.add_argument('--no-graph', action='store_true')
    a = p.parse_args()
    if not re.fullmatch('[a-zA-Z0-9_-]+', a.run) or not 0 <= a.seed <= 4000:
        p.error('Invalid run name or seed')
    warp = a.backend=='warp'
    if warp:
        a.workers = 512 if a.worlds is None else a.worlds
    elif a.worlds is not None or a.curriculum!='random' or a.deterministic_physics or a.map_kind!='quadrant':
        p.error('--worlds, --deterministic-physics, random rooms and curricula require --backend warp')
    if min(a.workers,a.episodes,a.every,a.mini_chunks)<1 or a.benchmark < 0:
        p.error('Use positive batch sizes, positive episode counts and a non-negative benchmark count')
    if not warp and not 4 <= a.workers <= 32:
        p.error('Use 4 to 32 CPU workers')
    if not a.benchmark and (a.episodes%a.workers or a.every%a.workers):
        p.error('episodes and every must be multiples of workers')
    retry=a.curriculum in ('subgame','uniform')
    if a.random_teams is None:
        a.random_teams = a.map_kind=='rooms' and not retry
    if a.random_teams and (a.map_kind!='rooms' or not warp or retry):
        p.error('Random teams require Warp rooms with the random or balance curriculum')
    if a.room_supervision:
        if a.map_kind!='rooms' or a.variant!='both' or a.benchmark or retry:
            p.error('Room supervision requires a paired, non-benchmark room experiment')
        from room_control import LOGS, wait_if_paused
    if retry and not a.benchmark and (a.episodes%(2*a.workers) or a.every%(2*a.workers)):
        p.error('For subgames use multiples of 2 * worlds. Counts are 80-step equivalents.')
    from quadrant import Worlds, T
    from recurrent import torch, Model
    from ppo import Sampler, optimizer, update, GAMMA, LAMBDA, CHUNK, EPOCHS
    from history import RUNS, record, dumps, earlier_stages
    from train import score, TEST_MAPS
    import numpy as np
    dev = ('cuda' if torch.cuda.is_available() else 'cpu') if a.device=='auto' else a.device
    torch.set_num_threads(1 if dev=='cuda' else a.cpu_threads)
    if dev=='cuda' and not torch.cuda.is_available():
        p.error('Requested CUDA is not available')
    if warp:
        if dev!='cuda':
            p.error('The Warp simulator requires the CUDA learner')
        from warp_rollout import WarpWorlds, WarpSampler
        from warp_model import wp,mjw,mujoco
        if retry:
            from subgames import Bank
        Sampler = WarpSampler
    version = 3 if warp else 2
    graph = dev=='cuda' and not a.no_graph
    names = ['local','god'] if a.variant=='both' and not a.benchmark else [
        'god' if a.variant=='god' else 'local']
    root = RUNS/a.run
    if not a.benchmark and root.exists():
        p.error('Pick a new --run directory to preserve old recordings')
    print('Device',torch.cuda.get_device_name(0) if dev=='cuda' else dev,'workers',a.workers,
          'graph',graph,flush=True)
    trainers = {}
    resumed_schedule = None
    stable_eval = a.deterministic_physics
    if a.resume:
        common = set.intersection(*[{path.name for path in (a.resume/name).glob('checkpoint_*.pt')}
                                     for name in names])
        if not common:
            p.error('No shared completed checkpoint found')
    for name in names:
        torch.manual_seed(a.seed)
        model = Model().to(dev)
        opt = optimizer(model)
        rng = torch.Generator(device=dev).manual_seed(a.seed)
        start = 0
        mixed_from = 0
        if a.resume:
            state = torch.load(a.resume/name/max(common),map_location='cpu',weights_only=True)
            cfg = state['config']
            if (cfg['variant'],cfg['seed'],cfg['workers'],cfg['format'],cfg['device']) != (
                    name,a.seed,a.workers,version,dev):
                p.error('Variant, seed, workers, network format and device must match')
            if cfg['mini_chunks']!=a.mini_chunks or cfg.get('curriculum','random')!=a.curriculum:
                p.error('PPO batch size and curriculum must match')
            if cfg.get('map_kind','quadrant')!=a.map_kind:
                p.error('Map type must match the checkpoint. Use a new run for a new map type.')
            if warp:
                if cfg.get('deterministic_physics',False)!=a.deterministic_physics:
                    p.error('Keep the same physics determinism when resuming')
                stable_eval = cfg.get('stable_eval',False)
                if cfg['arms']!=names:
                    p.error('Paired curricula must be resumed with their original arms')
                resumed_schedule = state['schedule']
            start = state['episodes']
            if cfg.get('random_teams') and not a.random_teams:
                p.error('Cannot resume a mixed-team checkpoint in fixed-team mode')
            if a.random_teams:
                mixed_from = cfg.get('random_teams_from',start)
            if start >= a.episodes:
                p.error('Specify a higher --episodes total')
            model.load_state_dict(state['model'])
            opt.load_state_dict(state['optimizer'])
            rng.set_state(state['rng'])
        config = dict(format=version,variant=name,seed=a.seed,workers=a.workers,device=dev,
                      backend=a.backend,curriculum=a.curriculum,arms=names,
                      cpu_threads=torch.get_num_threads(),
                      episodes=a.episodes,every=a.every,run=a.run,start_episode=start,
                      resume=str(a.resume) if a.resume else None,torch=str(torch.__version__),
                      numpy=np.__version__,eval_maps=TEST_MAPS,graph=graph,
                      gamma=GAMMA,gae_lambda=LAMBDA,chunk=CHUNK,epochs=EPOCHS,
                      mini_chunks=a.mini_chunks,horizon=T,parameters=sum(p.numel() for p in model.parameters()))
        if warp:
            config.update(map_kind=a.map_kind,mujoco=mujoco.__version__,warp=wp.__version__,mjwarp=mjw.__version__,multiccd=False,
                          deterministic_physics=a.deterministic_physics,stable_eval=stable_eval,
                          evidence=True)
            if a.random_teams:
                config.update(random_teams=True,random_teams_from=mixed_from)
            if retry:
                config.update(restart_ticks=Bank.cuts,episode_unit='80 new steps',
                              uniform_fraction=.1 if a.curriculum=='subgame' else 1.)
        sampler = Sampler(model,name=='god',a.workers,graph)
        test = Sampler(model,name=='god',len(TEST_MAPS),graph) if not a.benchmark else None
        trainers[name] = dict(model=model,opt=opt,rng=rng,config=config,sampler=sampler,
                              test=test,start=start,folder=root/name)
    if not a.benchmark:
        root.mkdir(parents=True,exist_ok=False)
        for entry in trainers.values():
            entry['folder'].mkdir()
            (entry['folder']/'config.json').write_text(dumps(entry['config']),encoding='utf-8')
            if a.resume and entry['config'].get('random_teams_from')!=entry['start']:
                earlier_stages(a.resume/entry['folder'].name,entry['folder'],entry['start'])
    began = time.perf_counter()

    def log(name,kind,n,stats,**extra):
        fields = score(stats) if stats is not None else {}
        if warp and kind=='train':
            weights = worlds.weights
            fields.update(layouts=int(worlds.training.layout.unique().numel()),
                          map_tv=float((weights-worlds.schedule.base).abs().sum().item()/2),
                          map_seed=1000000+a.seed*1000000+n-a.workers)
        if stats is not None:
            if a.random_teams:
                fields['matchups'] = dict(Counter(s['matchup'] for s in stats))
            for field in ('never_seen','longest_view_s','box_prep_m'):
                fields[field] = float(np.mean([r[field] for r in stats]))
        row = dict(kind=kind,episodes=n,steps=n*T,seconds=round(time.perf_counter()-began,3),
                   **fields,**extra)
        if kind=='eval':
            row['maps']=stats
        if not a.benchmark:
            with (root/name/'metrics.jsonl').open('a',encoding='utf-8') as f:
                f.write(dumps(row)+'\n')
        print(name,kind,n,' '.join(f'{k}={row[k]:.4g}' for k in (
            'hidden','macro_f1','never_seen','seconds','rollout_s','update_s','episodes_s','approx_kl')
            if k in row),row.get('matchups',''),flush=True)

    def save(name,n):
        e = trainers[name]
        model = e['model']
        dest = e['folder']
        suffix = f'{n*T:09}'
        # Do not advertise a partially-written policy or checkpoint to the game.
        chk = dest/f'checkpoint_{suffix}.pt'
        torch.save(dict(episodes=n,config=e['config'],model=model.state_dict(),
                        optimizer=e['opt'].state_dict(),rng=e['rng'].get_state(),
                        schedule=worlds.schedule.state() if warp else None),chk.with_suffix('.part'))
        chk.with_suffix('.part').replace(chk)
        path = dest/f'policy_{suffix}.npz'
        with path.with_suffix('.part').open('wb') as f:
            np.savez(f,**{k:v.cpu().numpy() for k,v in model.state_dict().items()
                          if k.startswith(('actor.','probe.'))})
        path.with_suffix('.part').replace(path)
        archive = {'archive':dest/f'inputs_{suffix}.npz'} if warp else {}
        _,stats,frames = e['test'].collect(worlds,TEST_MAPS,True,**archive)
        log(name,'eval',n,stats)
        record(dest/f'eval_{suffix}.json.gz',frames,kind='eval',steps=n*T)

    with (WarpWorlds(a.workers,a.curriculum,[] if a.benchmark else TEST_MAPS,graph,
                     a.deterministic_physics,stable_eval,a.map_kind,a.random_teams)
          if warp else Worlds(a.workers)) as worlds:
        if resumed_schedule is not None:
            worlds.schedule.restore(resumed_schedule)
        if not a.benchmark:
            for name,e in trainers.items():
                save(name,e['start'])
        times=[]
        warmup=2 if retry else 1
        limit = a.workers*warmup*(1+a.benchmark) if a.benchmark else a.episodes
        for n in range(min(e['start'] for e in trainers.values()),limit,a.workers):
            continuation=retry and (n//a.workers)%2==1
            if warp:
                worlds.begin_batch()
            for name,e in trainers.items():
                if n < e['start']:
                    continue
                capture = not a.benchmark and not continuation and (n==e['start'] or n%a.every==0)
                seeds = range(1000000+a.seed*1000000+n,1000000+a.seed*1000000+n+a.workers)
                t = time.perf_counter()
                extra={}
                starts=bank=None
                if continuation:
                    source=e.pop('bank')
                    data,starts,reports=source.collect(e['sampler'],worlds.training,seeds[0])
                    if source.examples:
                        source.export(e['folder'],(n-a.workers)*T,seeds[0]-a.workers,name=='god')
                    stats=frames=None
                    del source
                    if not a.benchmark:
                        path=e['folder']/f'restarts_{n*T:09}.json'
                        path.write_text(dumps(dict(source_steps=(n-a.workers)*T,seed=seeds[0],
                                                   batches=reports)),encoding='utf-8')
                    extra['restarts']=[{k:v for k,v in r.items() if k!='source_indices'} for r in reports]
                elif retry:
                    bank=e['bank']=Bank(a.curriculum)
                    data,stats,frames=e['sampler'].collect(worlds,seeds,capture,bank=bank)
                else:
                    data,stats,frames = e['sampler'].collect(worlds,seeds,capture)
                middle = time.perf_counter()
                results = update(e['model'],e['opt'],data,name=='god',e['rng'],a.mini_chunks,
                                 starts=starts,bank=bank)
                del data,starts,bank
                end = time.perf_counter()
                count = n+a.workers
                if n>=e['start']+warmup*a.workers:
                    times.append((middle-t,end-middle))
                log(name,'retry' if continuation else 'train',count,stats,
                    rollout_s=middle-t,update_s=end-middle,episodes_s=a.workers/(end-t),**extra,**results)
                if capture:
                    record(e['folder']/f'train_{n*T:09}.json.gz',frames,kind='train',steps=n*T)
            if warp:
                worlds.finish_batch()
            if not a.benchmark and (count%a.every==0 or count==limit):
                for name in trainers:
                    save(name,count)
                if a.room_supervision:
                    wait_if_paused(LOGS,f'Seed {a.seed} / {count:,} episodes')
        if times:
            rollout,learn = np.mean(times,axis=0)
            print(dumps(dict(device=dev,workers=a.workers,graph=graph,batches=len(times),
                            backend=a.backend,mini_chunks=a.mini_chunks,curriculum=a.curriculum,
                            rollout_s=rollout,update_s=learn,episodes_s=a.workers/(rollout+learn),
                            peak_cuda_mib=torch.cuda.max_memory_allocated()/2**20 if dev=='cuda' else 0)),
                  flush=True)


if __name__=='__main__':
    main()
