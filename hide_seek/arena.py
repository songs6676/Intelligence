"""The research environment and the interactive match use the same physics."""
from pathlib import Path
import sys
import math
import numpy as np
import mujoco
import duel
import roster

ROOT = Path(__file__).resolve().parent
for folder in ('upstream', 'upstream/vendor', 'upstream/vendor/mujoco-worldgen'):
    sys.path.insert(0, str(ROOT / folder))
from mae_envs_mujoco.envs.hide_and_seek import make_env
from mae_envs.wrappers.manipulation import LockObjWrapper, dist_pt_to_cuboid

HZ = 40
PREP = 12 * HZ  # Original training / archived CPU evaluation.
LIVE_PREP = 10 * HZ
END = 30 * HZ
QUADRANT_STEPS = 80
QUADRANT_PREP = 32
SUBSTEPS = 15
OTHERS = (np.arange(4)[:, None] - np.arange(1, 4)) % 4
ENTITIES = (
    ('agent_qpos_qvel', 'mask_aa_obs'),
    ('box_obs', 'mask_ab_obs'),
    ('ramp_obs', 'mask_ar_obs'),
)


def observations(raw, god):
    """The only batch to pass to a learned policy. Never modify simulator masks."""
    result = {k: raw[k].copy() for k in ('observation_self', 'lidar')}
    for features, key in ENTITIES:
        mask = raw[key].astype(bool, copy=True)
        if god:
            mask[:2] = True
        if 'present' in raw:
            mask[~raw['present']] = False
            if key == 'mask_aa_obs':
                mask &= raw['present'][OTHERS]
        result[key] = mask
        result[features] = np.where(mask[..., None], raw[features], 0.)
    return result


def visibility(obs):
    seen = np.eye(4, dtype=bool)
    seen[np.arange(4)[:, None], OTHERS] = obs['mask_aa_obs']
    return np.column_stack((seen, obs['mask_ab_obs'], obs['mask_ar_obs'])).astype(bool)


def neutral():
    return dict(action_movement=np.full((4, 3), 5, int),
                action_glueall=np.zeros(4, int), action_pull=np.zeros(4, int))


class Arena:
    def __init__(self, seed=1, *, quadrant=False, extended=False, map_kind='quadrant', teams=None):
        # The reference quadrant has 80 actions at 15 MuJoCo substeps each.
        # Live play keeps the original 40 Hz controls and 30 second match.
        if map_kind not in ('quadrant', 'rooms'):
            raise ValueError('Unknown map type')
        self.map_kind = map_kind
        self.quadrant = quadrant
        self.duel = extended
        self.teams = teams or ((1,1) if extended else (2,2))
        self.players = roster.slots(*self.teams)
        self.entities = self.players + [4,5,6]
        self.compact = len(self.players)<4
        self.team_size = self.teams[0]
        if map_kind=='quadrant' and self.teams not in ((1,1),(2,2)):
            raise ValueError('Unequal teams require random rooms')
        short = quadrant and not extended
        self.end = QUADRANT_STEPS if short else END
        self.prep = QUADRANT_PREP if short else (LIVE_PREP if extended else PREP)
        self.hz = 200 / SUBSTEPS if short else HZ
        options = dict(door_size=3, p_door_dropout=.25)
        if quadrant:
            options = dict(door_size=2, p_door_dropout=.5,
                           quadrant_game_hider_uniform_placement=True,
                           restrict_rect=[.1, .1, 5.9, 5.9], penalize_objects_out=True)
        self.env = make_env(deterministic_mode=True, n_substeps=SUBSTEPS if short else 5,
                            horizon=self.end, prep_fraction=self.prep/self.end, prep_obs=True,
                            n_hiders=self.teams[0], n_seekers=self.teams[1], n_boxes=2, n_ramps=1,
                            n_lidar_per_agent=30, scenario='randomwalls' if map_kind=='rooms' else 'quadrant',
                            **options, lock_ramp=False,
                            lock_type='all_lock_team_specific',
                            lock_out_of_vision=False, grab_out_of_vision=False,
                            box_only_z_rot=True, rew_type='joint_zero_sum')
        self.room_walls = None
        if map_kind == 'rooms':
            from room_maps import RoomWalls
            self.room_walls = RoomWalls()
            self.env.unwrapped.modules[0] = self.room_walls
        self.locks = self.env
        while not isinstance(self.locks, LockObjWrapper):
            self.locks = self.locks.env
        self.god = False
        if extended:
            duel.install(self.env.unwrapped, not quadrant and self.room_walls is None and self.compact,
                         len(self.players))
        if not quadrant and self.room_walls is None:
            self.env.unwrapped.spawn_angles = (math.pi, 2.) if self.compact else (math.pi, -1.2, 2.0, 1.15)
        self.reset(seed)

    def reset(self, seed):
        self.seed = int(seed)
        if self.room_walls is not None:
            self.room_walls.seed = self.seed
        self.env.unwrapped.seed(self.seed)
        self.raw = self.env.reset()
        sim = self.env.unwrapped.sim
        self.m, self.d = sim._m, sim._d
        names = [f'agent{i}:particle' for i in range(len(self.players))] + [
            'moveable_box0', 'moveable_box1', 'ramp0:ramp']
        self.ids = np.array([self.m.body(n).id for n in names])
        assert np.array_equal(self.m.jnt_bodyid, np.repeat(self.ids, 4))
        if self.compact:
            ids = np.zeros(7, dtype=int)
            ids[self.entities] = self.ids
            self.ids = ids
        self.walls = np.array([
            [*self.d.geom_xpos[i, :2], *self.m.geom_size[i, :2]]
            for i in range(self.m.ngeom) if self.m.geom(i).name.startswith('wall')
            and self.m.geom_size[i, 2] < 1])
        self.patrol = None
        if self.room_walls is not None:
            from room_maps import Patrol
            self.patrol = Patrol(self.room_walls.grid)
        self.goals = self.doorways() if self.patrol is None else []
        self.last = [None] * 4
        self.tick = self.hidden = self.exposed = 0
        self.actions = None
        self.update()

    def doorways(self):
        # Both teams know the layout. Only stationary walls are used to plan routes.
        result = []
        for axis in (0, 1):
            starts = [0.15, 3.15][axis]
            stop = [3.05, 5.85][axis]
            walls = sorted((w[1-axis] - w[3-axis], w[1-axis] + w[3-axis])
                           for w in self.walls if abs(w[axis] - 3.1) < .001)
            for low, high in walls + [(stop, stop)]:
                if low - starts > .36:
                    p = np.array([3.1, 3.1])
                    p[1-axis] = (low + starts) / 2
                    normal = np.array([1., 0.]) if not axis else np.array([0., -1.])
                    result.append((p, normal))
                starts = max(starts, high)
        return result

    def update(self):
        self.pos = self.d.xpos[self.ids]
        self.yaw = self.d.qpos[3::4].copy()
        if self.compact:
            yaw = np.zeros(7)
            yaw[self.entities] = self.yaw
            self.yaw = yaw
            if 'present' not in self.raw:
                self.raw = duel.expand(self.raw, self.players)
        self.local = visibility(self.raw)
        self.seen = visibility(observations(self.raw, self.god))
        if self.compact:
            missing = np.flatnonzero(~self.raw['present'])
            for mask in (self.local, self.seen):
                mask[missing] = False
                mask[:,missing] = False

    def step(self, action):
        self.actions = np.column_stack((action['action_movement'], action['action_pull'],
                                        action['action_glueall'])).tolist()
        if self.compact:
            for i in np.flatnonzero(~self.raw['present']):
                self.actions[i] = [5,5,5,0,0]
        if self.duel:
            action = duel.drive(self, action)
        elif self.compact:
            action = {k:v[self.players] for k,v in action.items()}
        self.raw, reward, done, info = self.env.step(action)
        if info.get('discard_episode'):
            raise RuntimeError('MuJoCo discarded this episode')
        self.tick += 1
        self.update()
        if self.tick > self.prep:
            # An out-of-bounds penalty changes training returns, not visibility.
            if not self.local[2:, :2].any():
                self.hidden += 1
            else:
                self.exposed += 1
        return reward, done

    def bot(self, i):
        """Demo opponents. No learned weights and no privileged target positions."""
        here = self.pos[i, :2]
        targets = [j for j in range(4) if i//2 != j//2 and self.seen[i, j]]
        if targets:
            target = min((self.pos[j, :2] for j in targets),
                         key=lambda x: np.linalg.norm(x - here))
            self.last[i] = (self.tick, target.copy())
        if self.last[i] and self.tick - self.last[i][0] < self.hz:
            diff = self.last[i][1] - here
            if i >= 2:
                return diff
            # Flee towards a free direction, using only the local range sensors.
            angles = np.arange(30) * (math.pi / 15)
            dirs = np.stack((np.cos(angles), np.sin(angles)), axis=1)
            free = np.minimum(1., self.raw['lidar'][i, :, 0])
            return dirs[np.argmax(free - dirs @ diff / max(.1, np.linalg.norm(diff)))]
        if self.patrol is not None:
            if self.tick < self.prep:
                return (0., 0.)
            return self.patrol.direction(i, here)
        if i < 2:
            if self.tick < self.prep:
                return (0., 0.)
            return np.array([(4.1, .65), (5.35, 2.6), (5.35, .65), (3.7, 2.45)][
                (2 * i + self.tick // 74) % 4]) - here
        if self.tick < self.prep:
            return (0., 0.)
        t = int((self.tick - self.prep) * HZ/self.hz)
        if self.goals and (here[0] < 3.28 or here[1] > 2.92):
            p, n = self.goals[(i - 2 + t // 200) % len(self.goals)]
            if np.dot(here - p, n) < -.32 or abs((here - p) @ n[::-1]) > .22:
                return p - .275*n - here
            return p + .65*n - here
        return np.array([(5.5, .6), (3.65, 2.6), (3.7, .65), (5.4, 2.6)][
            (t // 60 + i) % 4]) - here

    def drive(self, players, policy=None, scripted_seekers=False):
        """Map human/bot intentions to the upstream discrete controls."""
        action = neutral() if policy is None else policy
        if self.duel or any(not float(row[4]).is_integer() for row in players.values()):
            action['action_movement'] = action['action_movement'].astype(np.float64)
        if scripted_seekers:
            action['action_movement'][2:] = 5
        lock = self.locks
        widths = self.m.geom_size[np.concatenate(lock.obj_geom_ids)]
        dist = dist_pt_to_cuboid(self.pos[:4], self.pos[4:6], widths,
                                  self.d.xquat[self.ids[4:6]])
        near = (dist <= lock.lock_radius) & self.local[:, 4:6]
        for body,i in enumerate(self.players):
            if i in players:
                # Right, forward and yaw are independent. Rightwards mouse
                # motion decreases MuJoCo yaw. W follows the physical heading.
                right, forward, hold, toggle, turn = players[i]
                s, c = math.sin(self.yaw[i]), math.cos(self.yaw[i])
                x, y = forward*s - right*c, -forward*c - right*s
                action['action_movement'][i, 2] = 5 - np.clip(turn, -5, 5)
            elif policy is not None and not (scripted_seekers and i>=2):
                continue
            else:
                x, y = self.bot(i)
                hold = toggle = False
            owned = lock.obj_locked & ((lock.which_locked >= self.teams[0]) == (i>=2))
            keep = bool(np.any(owned & near[i]))
            action['action_glueall'][i] = keep != bool(toggle)
            action['action_pull'][i] = hold and not toggle
            norm = math.hypot(x, y)
            if norm > .07:
                speed = 1.45 if i in players else 1.1
                desired = np.array([x, y]) * (speed / norm)
                delta = math.atan2(x, -y) - self.yaw[i]
                if i not in players:
                    turn = math.atan2(math.sin(delta), math.cos(delta))
                    action['action_movement'][i, 2] += int(np.clip(round(10 * turn), -5, 5))
            else:
                desired = np.zeros(2)
            if self.duel:
                action['action_movement'][i,:2] = 5 + desired/duel.SPEED
                continue
            v = self.d.qvel[4*body:4*body+2]
            command = (10*desired + 24*(desired-v)) / 18
            # A human or scripted controller owns both axes outright. The
            # network has also sampled this slot, so never add to its choice.
            action['action_movement'][i, :2] = 5 + np.clip(np.rint(command), -3, 3).astype(int)
        return self.step(action)

    def fan(self, i):
        # Decorative floor projection, truncated for readability. Visibility
        # and rewards always use the original 3D ray to the target.
        angles = self.yaw[i] - math.pi/2 + np.linspace(-.375*math.pi, .375*math.pi, 53)
        rays = np.column_stack((np.cos(angles), np.sin(angles), np.zeros_like(angles)))
        point, hit = self.pos[i], np.zeros(1, np.int32)
        distances = np.array([mujoco.mj_ray(self.m, self.d, point, ray, None, 1,
                                             int(self.ids[i]), hit) for ray in rays])
        return np.clip(distances, 0, 1.45).round(3).tolist()

    def state(self, fans=True):
        locks = np.where(self.locks.obj_locked, 1+(self.locks.which_locked>=self.teams[0]), 0)
        grip = np.full(4,-1)
        grip[self.players] = np.where(self.d.eq_active, self.m.eq_obj2id-self.ids[4]+4, -1)
        return dict(**({'active':self.players} if self.duel or self.compact else {}),
                    **({'map_kind':'rooms','rooms':self.room_walls.count} if self.room_walls else {}),
                    seed=self.seed, t=self.tick, prep=self.prep, end=self.end, hz=self.hz,
                    walls=self.walls.round(4).tolist(), god=self.god,
                    poses=np.column_stack((self.pos, self.yaw)).round(5).tolist(),
                    vis=self.seen.astype(int).tolist(), local=self.local.astype(int).tolist(),
                    fans=[self.fan(i) if i in self.players else [] for i in range(4)] if fans else [], actions=self.actions,
                    locks=locks.tolist(), grip=grip.tolist(), hidden=self.hidden,
                    exposed=self.exposed, found=bool(self.local[2:, :2].any()))
