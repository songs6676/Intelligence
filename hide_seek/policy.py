"""Shared observation encoder and NumPy inference for recorded PPO policies."""
import numpy as np
from arena import observations, ENTITIES

REPEAT = 4  # 10 decisions/s and 40 physics frames/s.
BINS = (3, 3, 3, 2, 2)


def features(a, relative=False):
    obs = observations(a.raw, a.god)
    own = obs['observation_self']
    self_vec = np.column_stack((own[:, :3]/6, np.cos(own[:, 3]), np.sin(own[:, 3]),
                                own[:, 4:8]/5, own[:, 8:], obs['lidar'][:, :, 0]/6))
    chunks = [self_vec]
    for name, key in ENTITIES:
        x = obs[name].copy()
        x[:, :, :3] /= 6
        if name == 'agent_qpos_qvel':
            if relative:
                # Compute relative cues only for visible entities. A bearing
                # cannot expose the location or orientation of a hidden agent.
                delta = (own[:, None, :2]/6 - x[:, :, :2]) * obs[key][..., None]
                dist = np.linalg.norm(delta, axis=2)
                towards = (delta[:, :, 0]*np.sin(x[:, :, 3]) -
                           delta[:, :, 1]*np.cos(x[:, :, 3])) / np.maximum(dist, .001)
                opponent = (own[:, None, 8] != x[:, :, 8]) & obs[key]
                chunks.extend([dist, towards * opponent, opponent])
            chunks.append(np.cos(x[:, :, 3]) * obs[key])
            x[:, :, 3] = np.sin(x[:, :, 3])
            x[:, :, 4:8] /= 5
        else:
            x[:, :, 5:9] /= 5
        chunks.extend((x.reshape(4, -1), obs[key]))
    return np.concatenate(chunks, axis=1).astype(np.float32)


def sample(logits, rng):
    parts = np.split(logits, np.cumsum(BINS)[:-1], axis=1)
    choices, lp = [], np.zeros(4, np.float32)
    for part in parts:
        probs = np.exp(part - part.max(1, keepdims=True))
        probs /= probs.sum(1, keepdims=True)
        draws = (rng.random((4, 1)) > np.cumsum(probs, axis=1)[:, :-1]).sum(1)
        choices.append(draws)
        lp += np.log(probs[np.arange(4), draws])
    return np.column_stack(choices), lp


def decode(choices):
    return dict(action_movement=5+(choices[:, :3]-1)*2,
                action_pull=choices[:, 3].copy(), action_glueall=choices[:, 4].copy())


class Memory:
    """Four consecutive observations of relative geometry. No reward or global state."""
    def __init__(self):
        self.history = []
        self.vision = None

    def encode(self, a):
        if self.vision != a.god or not a.tick:
            self.history.clear()
            self.vision = a.god
        obs = observations(a.raw, a.god)
        own = obs['observation_self']
        peers = obs['agent_qpos_qvel']
        opponents = (peers[:, :, 8] != own[:, None, 8]) & obs['mask_aa_obs']
        delta = (peers[:, :, :2]-own[:, None, :2])*opponents[..., None]
        dist = np.linalg.norm(delta, axis=2)
        u = delta / np.maximum(.001, dist[..., None])
        angle = peers[:, :, 3]
        facing = -np.sin(angle)*u[:, :, 0]+np.cos(angle)*u[:, :, 1]
        record = np.column_stack((opponents, u.reshape(4, -1), dist/6, facing,
                                  np.sin(own[:,3]), np.cos(own[:,3]),
                                  own[:, :2]/6, own[:,4:6]/4)).astype(np.float32)
        self.history.append(record)
        self.history = self.history[-4:]
        return np.column_stack([features(a, True)]+[self.history[0]]*(4-len(self.history))+self.history)


def infer_pair(params, x):
    outputs = []
    for prefix, part in zip(('blue.', 'red.'), (x[:2], x[2:])):
        def layer(name, v):
            return v @ params[prefix+name+'.weight'].T + params[prefix+name+'.bias']
        h = np.tanh(layer('body.0', part))
        h = np.tanh(layer('body.2', h))
        if prefix=='blue.':
            risk = layer('predict.2', np.tanh(layer('predict.0', part)))
            h = np.column_stack((h, risk))
        outputs.append(layer('actor', h))
    return np.row_stack(outputs), risk[:, 0]


class Policy:
    """Original NumPy policies stay portable. Load torch only for recurrent exports."""
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as archive:
            self.params = dict(archive)
        self.recurrent = None
        if 'actor.memory.weight_ih_l0' in self.params:
            from recurrent import Player
            self.recurrent = Player(self.params)
            self.params.clear()
        self.reset()

    def reset(self, seed=1):
        if self.recurrent is not None:
            self.recurrent.reset(seed)
        self.memory = Memory()
        self.rng = np.random.default_rng(seed)
        self.choices = None

    def act(self, a):
        if self.recurrent is not None:
            result = self.recurrent.act(a)
            self.prediction = self.recurrent.prediction
            return result
        if 'blue.actor.weight' in self.params:
            if self.choices is None or a.tick % REPEAT == 0 or self.memory.vision != a.god:
                logits, risk = infer_pair(self.params, self.memory.encode(a))
                self.prediction = risk >= 0
                self.choices, _ = sample(logits, self.rng)
            return decode(self.choices)
        if self.choices is None or a.tick % REPEAT == 0:
            def layer(key, data):
                return data @ self.params[key+'.weight'].T + self.params[key+'.bias']
            x = features(a, relative='predict.0.weight' in self.params)
            h = np.tanh(layer('body.0', x))
            h = np.tanh(layer('body.2', h))
            if 'predict.0.weight' in self.params:
                risk = layer('predict.2', np.tanh(layer('predict.0', x)))
            else:
                risk = layer('risk', h)
            self.prediction = risk[:, 0] >= 0
            logits = layer('actor', np.column_stack((h, risk)))
            self.choices, _ = sample(logits, self.rng)
        return decode(self.choices)
