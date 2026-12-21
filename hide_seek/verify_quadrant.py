"""Audit paired recordings against the saved GPU and in-game policies."""
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import argparse
import gzip
import json
import numpy as np


def main():
    from history import RUNS
    from quadrant import Worlds, Arena, T, reset
    from recurrent import Model, torch
    from policy import Policy
    from ppo import Sampler
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run',default='quadrant17')
    args=p.parse_args()
    base=RUNS/args.run
    torch.set_num_threads(1)
    folders=[base/'local',base/'god']
    config=[json.loads((f/'config.json').read_text(encoding='utf-8')) for f in folders]
    for k in ('seed','horizon','workers','episodes','every','device','format','eval_maps'):
        assert config[0][k]==config[1][k],k
    cfg=config[0]
    map_kind = cfg.get('map_kind','quadrant')
    assert map_kind == config[1].get('map_kind','quadrant')
    assert cfg['format'] in (2,3) and cfg['horizon']==T
    warp = cfg['format']==3
    if warp:
        from warp_rollout import WarpSampler, WarpWorlds
        Sampler = WarpSampler
    mixed_from=cfg.get('random_teams_from',0)
    assert mixed_from==config[1].get('random_teams_from',0)
    if not mixed_from:
        with np.load(folders[0]/'policy_000000000.npz') as x, np.load(folders[1]/'policy_000000000.npz') as y:
            assert x.files==y.files and all(np.array_equal(x[k],y[k]) for k in x.files)
    seeds=cfg['eval_maps']
    a=Arena(quadrant=True,map_kind=map_kind)
    initial={}
    report={'seed':cfg['seed'],'device':cfg['device'],'backend':cfg.get('backend','cpu'),'stages':[]}
    stable = cfg.get('stable_eval',False)
    with (WarpWorlds(len(seeds),cfg['curriculum'],seeds,cfg['graph'],stable_eval=stable,map_kind=map_kind,
                     random_teams=cfg.get('random_teams',False))
          if warp else Worlds(len(seeds))) as worlds:
        for folder in folders:
            god=folder.name=='god'
            model=Model().to(cfg['device'])
            sampler=Sampler(model,god,len(seeds),cfg['graph'])
            log=[]
            for path in (folder/'earlier.jsonl',folder/'metrics.jsonl'):
                if path.exists():
                    log.extend(map(json.loads,path.read_text(encoding='utf-8').splitlines()))
            updates=[r for r in log if r['kind'] in ('train','retry')]
            assert [r['episodes'] for r in updates]==list(
                range(mixed_from+cfg['workers'],cfg['episodes']+1,cfg['workers']))
            if cfg.get('restart_ticks'):
                for i,row in enumerate(updates):
                    assert row['kind']==('retry' if i%2 else 'train')
                    if i%2:
                        path=folder/f"restarts_{i*cfg['workers']*T:09}.json"
                        saved=json.loads(path.read_text())['batches']
                        assert [b['tick'] for b in saved]==cfg['restart_ticks']
                        assert sum(b['steps'] for b in saved)==T
                        for b,logged in zip(saved,row['restarts'],strict=True):
                            indices=b.pop('source_indices')
                            assert b==logged and len(indices)==cfg['workers']
                            assert 0<=min(indices)<=max(indices)<cfg['workers']
                            assert len(set(indices))==b['distinct']
                            name=f"{(i-1)*cfg['workers']*T:09}"
                            if (folder/f'train_{name}.json.gz').exists():
                                cut=b['tick']
                                tapes=[]
                                for side in ('first','again'):
                                    path=folder/'branches'/f'{name}_{cut}_{side}.json.gz'
                                    with gzip.open(path,'rt',encoding='utf-8') as f:
                                        obj=json.load(f)
                                    assert obj['source_index']==indices[0] and obj['cut']==cut
                                    tape=obj['frames']
                                    assert len(tape)==T+1 and tape[-1]['t']==T
                                    assert tape[-1]['hidden']==sum(not s['found'] for s in tape[1+tape[0]['prep']:])
                                    tapes.append(tape)
                                assert tapes[0][:cut+1]==tapes[1][:cut+1]
                                report['branch_pairs']=report.get('branch_pairs',0)+1
            stages=[r for r in log if r['kind']=='eval']
            assert stages[-1]['episodes']==cfg['episodes']
            for row in stages:
                suffix=f"{row['steps']:09}"
                file=folder/f'policy_{suffix}.npz'
                with np.load(file,allow_pickle=False) as z:
                    missing,extra=model.load_state_dict({k:torch.from_numpy(z[k]) for k in z.files},strict=False)
                assert not extra and all(k=='value_scale' or k.startswith('critic.') for k in missing)
                check=folder/f'checkpoint_{suffix}.pt'
                if check.exists():
                    state=torch.load(check,map_location='cpu',weights_only=True)
                    assert state['episodes']==row['episodes']
                    for k,v in model.state_dict().items():
                        if k.startswith(('actor.','probe.')):
                            assert torch.equal(v.cpu(),state['model'][k]),k
                with gzip.open(folder/f'eval_{suffix}.json.gz','rt',encoding='utf-8') as f:
                    frames=json.load(f)['frames']
                assert len(frames)==T+1
                layout=(frames[0]['walls'],frames[0]['poses'])
                assert initial.setdefault(suffix,layout)==layout
                _,stats,tape=sampler.collect(worlds,seeds,True)
                if warp:
                    assert tape[0]==frames[0], (folder,suffix,'initial state')
                    chase = frames[frames[0]['prep']+1:]
                    assert frames[-1]['hidden']==sum(not f['found'] for f in chase)
                    np.testing.assert_allclose(frames[-1]['hidden']/len(chase),
                                               row['maps'][0]['hidden'],rtol=0,atol=1e-12)
                    assert all(np.isfinite(f['poses']).all() for f in frames)
                    assert all(f['found']==bool(np.array(f['local'])[2:,:2].any()) for f in frames)
                    match=sum(f['actions']==g['actions'] for f,g in zip(tape[1:],frames[1:]))
                    evidence = folder/f'inputs_{suffix}.npz'
                    verified = 0
                    if evidence.exists() or (cfg.get('evidence') and row['episodes']>=cfg['start_episode']):
                        verified = sampler.audit(evidence,seeds,frames,row['maps'])
                    report['stages'].append(dict(variant=folder.name,episodes=row['episodes'],
                        verified_frames=len(frames),matching_action_frames=match,
                        verified_decisions=verified,
                        identical_tape=tape==frames,identical_stats=stats==row['maps']))
                    print(folder.name,row['episodes'],'archived decisions',verified,
                          'independent simulation matches',match,'/',T,'identical',tape==frames,flush=True)
                    continue
                assert tape==frames, (folder,suffix,'GPU tape')
                assert stats==row['maps'],(folder,suffix,'per-map score')
                # Test independent single-game CPU inference. Float kernels can
                # differ near a sampling threshold. Report the first difference.
                ai=Policy(file)
                reset(a,seeds[0],god)
                ai.reset(seeds[0])
                match=T
                for i in range(T):
                    a.step(ai.act(a))
                    if a.actions!=frames[i+1]['actions']:
                        match=i
                        break
                if match==T:
                    assert a.state()==frames[-1]
                report['stages'].append(dict(variant=folder.name,episodes=row['episodes'],
                      verified_maps=len(seeds),verified_frames=len(frames),cpu_matching_steps=match))
                print(folder.name,row['episodes'],'training match OK, in-game actions',match,'/',T,flush=True)
    a.env.close()
    (base/'verification.json').write_text(json.dumps(report,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()
