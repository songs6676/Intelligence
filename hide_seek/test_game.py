import csv
import gzip
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from arena import Arena, PREP, END, ENTITIES, neutral, observations
from policy import features, Policy, Memory
from history import record, catalog, RUNS
from exam import aggregate
from server import Match


class TestGame(unittest.TestCase):
    def test_small_mouse_deltas_rotate_continuously(self):
        m=Match()
        m.command(dict(op='mode',value='hide'))
        m.command(dict(op='play'))
        angles=[m.arena.yaw[0]]
        for _ in range(40):
            m.command(dict(op='turn',value=.085))
            m.advance()
            angles.append(m.arena.yaw[0])
        # 1 horizontal pixel per tick should move the camera every tick.
        self.assertTrue(np.all(np.diff(angles)<-.002))
        self.assertLess(np.max(np.abs(np.diff(angles))),.006)

    def test_swipe_has_no_queued_rotation_after_release(self):
        m=Match()
        m.command(dict(op='mode',value='dual'))
        m.command(dict(op='play'))
        m.command(dict(op='turn',value=65))
        m.advance()
        self.assertEqual(m.arena.actions[0][2],0)
        m.advance()
        self.assertEqual(m.arena.actions[0][2],5)

    def test_player_replaces_network_actions(self):
        # The network proposes movement for everyone, even the occupied slots.
        a=Arena()
        for slot in range(4):
            for pressed in [False,True]:
                a.reset(1)
                network=neutral()
                network['action_movement'][:]=[3,7,3]
                network['action_pull'][:]=1
                network['action_glueall'][:]=1
                a.drive({slot:[0,int(pressed),False,False,0]}, network)
                own=a.actions[slot]
                if not pressed:
                    self.assertEqual(own,[5,5,5,0,0])
                elif slot==0:
                    self.assertEqual(own,[5,8,5,0,0])
                self.assertEqual(a.actions[(slot+1)%4],[3,7,3,1,1])

    def test_idle_split_with_trained_opponent(self):
        name='teams43-god-eval_000307200'
        if name not in catalog():
            self.skipTest('Requires the original teams43 checkpoint')
        m=Match()
        m.command(dict(op='policy',value=name))
        m.command(dict(op='mode',value='dual'))
        m.command(dict(op='play'))
        for _ in range(100):
            m.advance()
        for f in m.frames[1:]:
            for slot in (0,2):
                self.assertEqual(f['actions'][slot][:3],[5,5,5])
                np.testing.assert_allclose(f['poses'][slot][:2],m.frames[0]['poses'][slot][:2],atol=.0001)

    def test_headings_and_grab(self):
        m = Match()
        m.command(dict(op='mode', value='dual'))
        a = m.arena
        initial = a.pos.copy()
        m.command(dict(op='keys', value=[[0,1,True,False,0],[0,1,False,False,2]]))
        for _ in range(35):
            m.advance()
        self.assertTrue(a.d.eq_active[0])
        self.assertGreater(a.pos[5,1]-initial[5,1], .23)
        np.testing.assert_allclose(a.pos[2,:2], initial[2,:2], atol=.001)
        m.command(dict(op='keys', value=[[0,0,False,True,0]]))
        m.advance()
        self.assertFalse(a.d.eq_active[0])
        self.assertTrue(a.locks.obj_locked[1])
        box = a.pos[5,:2].copy()
        m.command(dict(op='keys', value=[[0,1,False,False,0]]))
        for _ in range(28):
            m.advance()
        np.testing.assert_allclose(a.pos[5,:2], box, atol=.03)
        m.command(dict(op='keys', value=[[0,0,False,True,0]]))
        m.advance()
        self.assertFalse(a.locks.obj_locked[1])
        self.assertEqual((a.prep,a.end-a.prep),(400,800))
        while a.tick<a.prep:
            m.advance()
        self.assertEqual(a.hidden+a.exposed,0)
        np.testing.assert_allclose(a.pos[2,:2], initial[2,:2], atol=.001)
        yaw = a.yaw.copy()
        m.command(dict(op='keys', value=[[0,0,False,False,-2],[0,0,False,False,2]]))
        for _ in range(8):
            m.advance()
        self.assertGreater(a.yaw[0]-yaw[0], .4)
        self.assertLess(a.yaw[2]-yaw[2], -.4)
        self.assertEqual(a.hidden+a.exposed, 8)
        m.command(dict(op='reset'))
        np.testing.assert_array_equal(initial, a.pos)

    def test_visibility_unchanged_for_red(self):
        a = Arena()
        original = {key:v.copy() for key,v in a.raw.items()}
        x = features(a, True)
        masked = Memory().encode(a)
        a.god=True
        a.update()
        y = features(a, True)
        full = Memory().encode(a)
        np.testing.assert_array_equal(masked[2:],full[2:])
        self.assertTrue(np.any(masked[:2] != full[:2]))
        self.assertTrue(np.any(x[:2] != y[:2]))
        np.testing.assert_array_equal(x[2:], y[2:])
        self.assertTrue(a.seen[:2].all())
        np.testing.assert_array_equal(a.local[2:],a.seen[2:])
        for key in a.raw:
            np.testing.assert_array_equal(original[key], a.raw[key])
        a.god=False
        local = observations(a.raw,False)
        for values, mask in ENTITIES:
            self.assertFalse(np.any(local[values][~local[mask]]))
            a.raw[values][~local[mask]]=9876
        np.testing.assert_array_equal(x, features(a, True))
        np.testing.assert_array_equal(masked, Memory().encode(a))

    def test_packet_matches_trace_and_paused_commands(self):
        match=Match()
        match.command(dict(op='play'))
        match.advance()
        self.assertEqual(match.packet(True), match.packet())
        match.command(dict(op='pause'))
        match.command(dict(op='mode',value='dual'))
        self.assertEqual(json.loads(match.packet())['mode'],'dual')
        self.assertEqual(match.frames[-1]['mode'],'watch')

    def test_wall(self):
        a=Arena()
        # Both actors look along x. The first ray crosses the fixed wall.
        for y, expected in [(.8,False),(2.1,True)]:
            a.reset(1)
            a.d.qpos[:2]=[3.36-.15,y-.15]
            a.d.qpos[8:10]=[2.4-.15,y-.15]
            a.d.qpos[11]=np.pi/2
            a.d.qpos[16:18]=[.35,3.9]
            a.env.unwrapped.sim.forward()
            a.step(neutral())
            self.assertEqual(a.local[2,0],expected)

    def test_zero_sum_and_replay(self):
        a=Arena()
        frames=[a.state()]
        for tick in range(1,END+1):
            a.god=bool(tick%2)
            r,done=a.step(neutral())
            np.testing.assert_array_equal(r[:2], -r[2:])
            if tick<=PREP:
                self.assertEqual(np.abs(r).sum(),0)
            else:
                self.assertEqual(bool(r[2]>0), bool(a.local[2:,:2].any()))
            if tick%120==0:
                frames.append(a.state())
        self.assertTrue(done)
        self.assertEqual(a.hidden+a.exposed, END-PREP)
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'test.json.gz'
            record(path,frames)
            with gzip.open(path,'rt') as stream:
                self.assertEqual(frames,json.load(stream)['frames'])

    def test_resume_boundary(self):
        for seed in (17,43):
            for vision in ('local','god'):
                old=RUNS/f'teams{seed}'/vision
                new=RUNS/f'teams{seed}b'/vision
                if not (new/'eval_000614400.json.gz').exists():
                    self.skipTest('Requires completed continuations')
                with np.load(old/'policy_000307200.npz') as before, \
                     np.load(new/'policy_000307200.npz') as resumed, \
                     np.load(new/'policy_000614400.npz') as final:
                    for k in before.files:
                        np.testing.assert_array_equal(before[k],resumed[k])
                    for k in ('blue.actor.weight','red.actor.weight','blue.predict.2.weight'):
                        self.assertFalse(np.array_equal(resumed[k],final[k]))
                with gzip.open(old/'eval_000307200.json.gz') as before, \
                     gzip.open(new/'eval_000307200.json.gz') as resumed:
                    self.assertEqual(before.read(),resumed.read())
                log=(new/'metrics.jsonl').read_text(encoding='utf-8').splitlines()
                self.assertEqual([r['episodes'] for r in map(json.loads,log) if r['kind']=='train'],
                                 list(range(260,513,4)))

    def test_saved_evaluations(self):
        a=Arena()
        entries=catalog()
        final={'study':153600,'teams17':307200,'teams43':307200,'teams17b':614400,'teams43b':614400}
        targets=[e for e in entries.values() if e['kind']=='eval' and
                 e['steps']==final.get(e['run'])]
        if not targets:
            self.skipTest('No study checkpoints in this workspace')
        for entry in targets:
            with gzip.open(entry['path'],'rt') as stream:
                frames=json.load(stream)['frames']
            self.assertEqual(len(frames),END+1)
            ai=Policy(entry['weights'])
            a.god=entry['variant']=='god'
            np.random.seed(1)
            a.reset(1)
            for frame in frames[1:]:
                a.step(ai.act(a))
                self.assertEqual(a.actions,frame['actions'])
            self.assertEqual(a.state(),frames[-1])

    def test_team_benchmarks(self):
        """Check per-map labels, pooled metrics and the actual fixed-opponent traces."""
        folders=[RUNS/run for run in ('teams17','teams43','teams17b','teams43b')
                 if (RUNS/run/'fixed-seekers.json').exists()]
        if not folders:
            self.skipTest('No paired benchmarks in this workspace')
        for folder in folders:
            extended=folder.name.endswith('b')
            first=6001 if extended else 5001
            steps=614400 if extended else 307200
            cases=[('fixed-seekers',10),('cross-play',8)]
            if not extended:
                cases.append(('initial-red',2))
            for name,count in cases:
                with (folder/(name+'.csv')).open(newline='') as src:
                    rows=list(csv.DictReader(src))
                summary=json.loads((folder/(name+'.json')).read_text(encoding='utf-8'))
                self.assertEqual(len(summary),count)
                self.assertEqual(len(rows),count*12)
                for report in summary:
                    self.assertEqual(report['red_steps'],{'fixed-seekers':None,
                                                          'cross-play':steps,'initial-red':0}[name])
                    group=[r.copy() for r in rows if int(r['steps'])==report['steps'] and
                           r['opponent']==report['opponent'] and r['vision']==report['vision']]
                    self.assertEqual([int(r['map']) for r in group],list(range(first,first+12)))
                    for r in group:
                        for k in ('tn','fp','fn','tp'):
                            r[k]=int(r[k])
                        for k in ('hidden','win','grab','lock'):
                            r[k]=float(r[k])
                        self.assertEqual(sum(r[k] for k in ('tn','fp','fn','tp')),360)
                    for k,v in aggregate(group).items():
                        self.assertEqual(report[k],v)
                    if name=='fixed-seekers':
                        path=folder/report['vision']/f"fixed_{report['steps']:09}.json.gz"
                        with gzip.open(path,'rt',encoding='utf-8') as src:
                            f=json.load(src)['frames']
                        self.assertEqual(len(f),END+1)
                        self.assertEqual(f[0]['seed'],first)
                        self.assertEqual(f[-1]['hidden']/(END-PREP),group[0]['hidden'])
                        self.assertEqual(2*sum(t['found'] for t in f[PREP+4::4]),
                                         group[0]['tp']+group[0]['fn'])


if __name__=='__main__':
    unittest.main()
