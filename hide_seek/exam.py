"""External evaluation. Paired maps with shared scripted or frozen neural seekers."""
from concurrent.futures import ProcessPoolExecutor
import os
os.environ['OPENBLAS_NUM_THREADS'] = '1'
import argparse
import csv
import json
import random
import roster
from collections import Counter
from functools import lru_cache
import numpy as np
from arena import Arena
from policy import Policy, REPEAT
from history import RUNS, dumps, record
from mujoco_worldgen.util.geometry import raycast



@lru_cache(maxsize=8)
def arena(quadrant=False, map_kind='quadrant',teams=None):
    return Arena(quadrant=quadrant,map_kind=map_kind,teams=teams)


@lru_cache(maxsize=32)
def mixed_for(directory):
    cfg = directory/'config.json'
    return cfg.is_file() and json.loads(cfg.read_text(encoding='utf-8')).get('random_teams',False)


@lru_cache(maxsize=32)
def map_for(directory):
    cfg = directory/'config.json'
    if not cfg.is_file():
        return 'quadrant'
    return json.loads(cfg.read_text(encoding='utf-8')).get('map_kind','quadrant')


@lru_cache(maxsize=4)
def load_policy(path):
    return Policy(path)


class Behavior:
    """Post-hoc physical measurements. Never enter a policy or a reward."""
    def __init__(self, a):
        self.streak = np.zeros((2,2), int)
        self.longest = self.hidden_run = self.escaped = 0
        self.first = None
        self.wall = self.box = 0
        self.initial = a.pos[4:6,:2].copy()
        self.geoms = dict(zip(a.players,a.env.unwrapped.metadata['agent_geom_idxs']))

    def observe(self, a):
        if a.tick == a.prep:
            self.prep_move = float(np.linalg.norm(a.pos[4:6,:2]-self.initial,axis=1).max())
        if a.tick <= a.prep:
            return
        visible = a.local[2:,:2]
        self.streak = (self.streak+1)*visible
        self.longest = max(self.longest,int(self.streak.max()))
        if visible.any():
            self.hidden_run = 0
            if self.first is None:
                self.first = (a.tick-a.prep)/a.hz
            return
        if self.first is not None:
            self.hidden_run += 1
            if self.hidden_run/a.hz >= .75:
                self.escaped = 1
        # Count only hidden ticks. At least one in-cone seeker-to-hider ray
        # must have the wall / box as its FIRST hit. Categories may overlap.
        wall = box = False
        for i in (2,3):
            if i not in a.players:
                continue
            facing = np.array([np.sin(a.yaw[i]),-np.cos(a.yaw[i])])
            for j in (0,1):
                if j not in a.players:
                    continue
                delta = a.pos[j,:2]-a.pos[i,:2]
                if delta@facing < np.cos(.375*np.pi)*np.linalg.norm(delta):
                    continue
                _,hit=raycast(a.env.unwrapped.sim,geom1_id=self.geoms[i],geom2_id=self.geoms[j])
                if hit is not None:
                    wall |= a.m.geom(hit).name.startswith('wall')
                    box |= int(a.m.geom_bodyid[hit]) in a.ids[4:6]
        self.wall += int(wall)
        self.box += int(box)

    def report(self,a):
        return dict(first_seen_s=self.first, never_seen=int(self.first is None),
                    longest_pair_s=self.longest/a.hz, escaped=self.escaped,
                    prep_box_m=self.prep_move, wall_s=self.wall/a.hz, box_s=self.box/a.hz)


def run(job, *, truth_log=None, disable_tools=False):
    path, seed, god, steps, opponent, red_file, capture = job
    ai = load_policy(path)
    teams = roster.lineup(seed) if mixed_for(path.parent) else None
    a = arena(bool(ai.recurrent),map_for(path.parent),teams)
    end, prep = a.end, a.prep
    repeat = 1 if ai.recurrent else REPEAT
    ai.reset(seed)
    # One model controlling both teams advances its recurrent state only once.
    red = load_policy(red_file) if red_file else None
    if red:
        red.reset(seed)
    random.seed(seed)
    np.random.seed(seed)
    a.god = god
    a.reset(seed)
    behavior = Behavior(a) if ai.recurrent else None
    frames = [a.state()] if capture else None
    cm = np.zeros(4, dtype=int)
    grab = lock = 0
    for t in range(end):
        action = ai.act(a)
        if disable_tools:
            # Still sample all five heads to keep the random stream paired.
            action['action_pull'][:2] = 0
            action['action_glueall'][:2] = 0
        if red:
            other = red.act(a) if red is not ai else action
            for k in action:
                action[k][2:] = other[k][2:]
            a.step(action)
        else:
            a.drive({}, action, scripted_seekers=True)
        if behavior:
            behavior.observe(a)
        if capture:
            frames.append(a.state())
        if (t+1)%repeat==0 and t>=prep:
            truth = int(a.local[2:, :2].any())
            if truth_log is not None:
                truth_log.append(truth)
            cm += np.bincount(2*truth + ai.prediction[:a.teams[0]].astype(int), minlength=4)
        grab += int(a.d.eq_active[:a.teams[0]].any())
        lock += int(np.any(a.locks.obj_locked & (a.locks.which_locked<a.teams[0])))
    if capture == 'switch':
        mask = 'god' if god else 'local'
        record(path.parent/'switch'/f'{steps}_{mask}_{seed}.json.gz', frames,
               kind='switch', steps=steps, trained_as=path.parent.name)
    elif capture:
        record(path.parent/f'fixed_{steps:09}.json.gz', frames, kind='fixed', steps=steps)
    return dict(map=seed, opponent=opponent, vision='god' if god else 'local', steps=steps,
                **({'matchup':f'{teams[0]}v{teams[1]}'} if teams else {}),
                hidden=a.hidden/(end-prep), win=int(a.hidden>a.exposed),
                grab=grab/end, lock=lock/end,
                **(behavior.report(a) if behavior else {}),
                **dict(zip(('tn','fp','fn','tp'), map(int, cm))))


def aggregate(rows):
    avg = {k: float(np.mean([r[k] for r in rows])) for k in ('hidden','win','grab','lock')}
    if 'matchup' in rows[0]:
        avg['matchups']=dict(Counter(r['matchup'] for r in rows))
    if 'longest_pair_s' in rows[0]:
        for k in ('longest_pair_s','wall_s','box_s','prep_box_m'):
            avg[k]=float(np.mean([r[k] for r in rows]))
        found=[r for r in rows if not r['never_seen']]
        avg.update(found_maps=len(found), escaped_maps=sum(r['escaped'] for r in found),
                   first_seen_s=float(np.mean([r['first_seen_s'] for r in found])) if found else None)
    tn,fp,fn,tp = (sum(r[k] for r in rows) for k in ('tn','fp','fn','tp'))
    n=tn+fp+fn+tp
    return dict(**avg, confusion=[[tn,fp],[fn,tp]], accuracy=(tp+tn)/n,
                majority=max(tn+fp,tp+fn)/n, precision=tp/max(1,tp+fp),
                recall=tp/max(1,tp+fn), f1=2*tp/max(1,2*tp+fp+fn),
                macro_f1=tp/max(1,2*tp+fp+fn)+tn/max(1,2*tn+fp+fn))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', default='study')
    parser.add_argument('--workers', type=int, default=4)
    comparison = parser.add_mutually_exclusive_group()
    comparison.add_argument('--cross', action='store_true')
    comparison.add_argument('--initial-red', action='store_true',
                            help='test final blue policies against the common initial red policy')
    comparison.add_argument('--switch-vision', action='store_true',
                            help='play each frozen final blue policy with both visual masks against the script')
    parser.add_argument('--first-map', type=int)
    parser.add_argument('--maps', type=int, default=12)
    parser.add_argument('--replay-only', action='store_true', help='recreate first map and verify it against CSV')
    args = parser.parse_args()
    folder = RUNS / args.run
    map_kind = map_for(folder/'local')
    if mixed_for(folder/'local')!=mixed_for(folder/'god'):
        parser.error('Both arms must use the same team sizes')
    if map_kind != map_for(folder/'god'):
        parser.error('Both arms must use the same map type')
    first = args.first_map or (9001 if map_kind=='rooms' else 5001 if args.run.startswith('teams') else 3001)
    seeds = range(first, first+args.maps)
    steps = sorted(set.intersection(*[
        {int(f.name.split('.')[0].split('_')[1]) for f in (folder/v).glob('eval_*.json.gz')}
        for v in ('local','god')]))
    if not steps or args.maps < 1:
        parser.error('Need paired checkpoints and at least one map')
    opponents = {'script':None}
    output = 'fixed-seekers'
    red_steps = None
    if args.switch_vision:
        if args.replay_only:
            parser.error('Vision tests never replace archived recordings')
        steps = [steps[-1]]
        output = 'vision-switch'
    elif args.cross:
        steps = sorted({steps[0],steps[-1]})
        output = 'cross-play'
        red_steps = steps[-1]
        opponents = {v:folder/v/f'policy_{steps[-1]:09}.npz' for v in ('local','god')}
    elif args.initial_red:
        output = 'initial-red'
        if steps[0] != 0 or len(steps)<2:
            parser.error('Need initial and final checkpoints')
        initial = [folder/v/'policy_000000000.npz' for v in ('local','god')]
        with np.load(initial[0]) as a, np.load(initial[1]) as b:
            if set(a.files)!=set(b.files) or any(not np.array_equal(a[k],b[k]) for k in a.files):
                parser.error('This control requires identical initial parameters')
        opponents = {'initial':initial[0]}
        steps = [steps[-1]]
        red_steps = 0
    if args.replay_only:
        if red_steps is not None:
            parser.error('Use replay-only for scripted opponents')
        seeds = [first]
    variants = ('local','god')
    views = [(v, mask) for v in variants for mask in (variants if args.switch_vision else (v,))]
    jobs = [(folder/v/f'policy_{step:09}.npz', seed, mask=='god', step, name, red,
             'switch' if args.switch_vision else seed==first and red is None)
            for name,red in opponents.items() for step in steps
            for seed in seeds for v,mask in views]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        result = list(pool.map(run, jobs))
    if args.switch_vision:
        for row, job in zip(result, jobs, strict=True):
            row['trained_as'] = job[0].parent.name
    base = folder/output
    if args.replay_only:
        with base.with_suffix('.csv').open(newline='') as source:
            checked = [r for r in csv.DictReader(source) if int(r['map'])==first]
        # csv.DictWriter serializes None as an empty cell on never-seen maps.
        if checked != [{k:'' if v is None else str(v) for k,v in row.items()} for row in result]:
            raise ValueError('Replay results differ from archived measurements')
        print('Verified',len(checked),'replays on map',first)
        return
    with base.with_suffix('.csv').open('w', newline='') as out:
        writer = csv.DictWriter(out, fieldnames=result[0])
        writer.writeheader()
        writer.writerows(result)
    summary = []
    for name in opponents:
        for step in steps:
            for trained, mask in views:
                rows=[r for r in result if r['vision']==mask and r['steps']==step and
                      r['opponent']==name and r.get('trained_as',mask)==trained]
                assert [r['map'] for r in rows]==list(seeds)
                group = dict(steps=step,vision=mask,maps=len(rows),first_map=first,opponent=name,
                             red_steps=red_steps, **aggregate(rows))
                if args.switch_vision:
                    group['trained_as'] = trained
                summary.append(group)
                print(name,step,trained,mask,*[round(group[k],4) for k in ('hidden','win','accuracy','macro_f1')],flush=True)
    tmp = base.with_suffix('.part')
    tmp.write_text(dumps(summary), encoding='utf-8')
    tmp.replace(base.with_suffix('.json'))


if __name__=='__main__':
    main()
