"""Shared recurrent policy and independent privileged critic, paper Fig. 2 / App. B."""
import sys
from pathlib import Path
import numpy as np
try:
    import torch
except ModuleNotFoundError:
    sys.path.append(str(Path(__file__).resolve().parents[1] / '.venv' / 'Lib' / 'site-packages'))
    import torch
from torch import nn
from torch.nn import functional as F
from quadrant import BINS, pack, decode

HIDDEN = 256
CHUNK = 10


def dense(d, h):
    return nn.Sequential(nn.Linear(d, h), nn.LayerNorm(h), nn.ReLU())


class MemoryNet(nn.Module):
    def __init__(self, privileged):
        super().__init__()
        self.privileged = privileged
        self.lidar = nn.Conv1d(1, 8, 3, padding=1, padding_mode='circular')
        self.own = dense(11 + 30*8, 128)
        self.entity = nn.ModuleList(dense(128+d, 128) for d in (11,12,9))
        self.qkv = nn.Linear(128, 3*128)
        self.project = nn.Linear(128,128)
        self.norm = nn.LayerNorm(128)
        self.fuse = dense(256,HIDDEN)
        self.memory = nn.LSTM(HIDDEN, HIDDEN)
        self.outnorm = nn.LayerNorm(HIDDEN)
        self.output = nn.Linear(HIDDEN, 1 if privileged else sum(BINS))
        nn.init.orthogonal_(self.output.weight, gain=1. if privileged else .01)
        nn.init.zeros_(self.output.bias)

    def encode(self, x, god):
        # x is [time * worlds * players, WIDTH]. Each row is an independent observer.
        own, rays, agents, boxes, ramps, mask = x.split((11,30,33,24,9,6), -1)
        me = self.own(torch.cat((own, self.lidar(rays.unsqueeze(1)).relu().flatten(1)), -1))
        # -1 means an empty slot. Even a global observer cannot see an absent actor.
        visible = mask > 0
        if self.privileged:
            visible = mask >= 0
        elif god:
            visible = visible | ((own[:,9:10] > .5) & (mask >= 0))
        embeddings = []
        for layer, block, count in zip(self.entity, (agents,boxes,ramps), (3,2,1)):
            embeddings.append(layer(torch.cat((me[:,None].expand(-1,count,-1),
                                               block.reshape(len(x),count,-1)), -1)))
        items = torch.cat(embeddings, 1).masked_fill(~visible[...,None], 0.)
        q,k,v = self.qkv(items).reshape(-1,6,3,4,32).permute(2,0,3,1,4).unbind(0)
        # A finite floor keeps all-hidden rows safe. The final masked mean is zero there.
        scores = ((q @ k.transpose(-1,-2)) * (32**-.5)).masked_fill(~visible[:,None,None], -1e4)
        attended = (scores.softmax(-1) @ v).transpose(1,2).reshape(-1,6,128)
        h = self.norm(items + self.project(attended)).masked_fill(~visible[...,None], 0.)
        pool = h.sum(1) / visible.sum(1,keepdim=True).clamp_min(1)
        return self.fuse(torch.cat((me, pool), -1))

    def forward(self, x, state=None, god=False):
        h = self.encode(x.flatten(0,1), god).reshape(*x.shape[:2], HIDDEN)
        seq, state = self.memory(h, state)
        seq = self.outnorm(seq)
        return self.output(seq), state, seq


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.actor = MemoryNet(False)
        self.critic = MemoryNet(True)
        # Read-only probe. Its loss never teaches the policy to hide, move, or chase.
        self.probe = nn.Sequential(dense(HIDDEN,64), nn.Linear(64,1))
        self.register_buffer('value_scale', torch.tensor(15.))


def sample(logits, draws):
    # One independent uniform draw per action head, including both binary actions.
    moves = logits[...,:33].unflatten(-1,(3,11))
    tools = logits[...,33:].unflatten(-1,(2,2))
    def draw(part, u):
        return (u[...,None] > part.softmax(-1).cumsum(-1)[...,:-1]).sum(-1)
    return torch.cat((draw(moves,draws[...,:3]), draw(tools,draws[...,3:])), -1)


def distribution(logits, actions):
    def stats(part, choice):
        lp = part.log_softmax(-1)
        logp = lp.gather(-1, choice[...,None].long()).squeeze(-1).sum(-1)
        return logp, -(lp.exp()*lp).sum((-1,-2))
    a,b = stats(logits[...,:33].unflatten(-1,(3,11)), actions[...,:3])
    c,d = stats(logits[...,33:].unflatten(-1,(2,2)), actions[...,3:])
    return a+c,b+d


class Player:
    """Only the actor and the probe are exported. No critic is loaded into a game."""
    def __init__(self, params):
        torch.set_num_threads(1)
        self.actor = MemoryNet(False).eval()
        self.probe = nn.Sequential(dense(HIDDEN,64),nn.Linear(64,1)).eval()
        for name, model in [('actor.', self.actor), ('probe.', self.probe)]:
            model.load_state_dict({k[len(name):]: torch.from_numpy(v)
                                   for k,v in params.items() if k.startswith(name)})
        self.reset(1)

    def reset(self, seed):
        self.state = self.choices = self.vision = None
        self.rng = np.random.default_rng(seed)

    @torch.no_grad()
    def act(self, a):
        # The training interval is 75 ms, three ticks in extended 40 Hz matches.
        repeat = 3 if a.hz == 40 else 1
        if self.vision != a.god:
            self.state = self.choices = None
            self.vision = a.god
        if self.choices is None or a.tick % repeat == 0:
            x = torch.from_numpy(pack(a.raw))[None]
            logits, self.state, seq = self.actor(x, self.state, a.god)
            self.prediction = self.probe(seq[0]).flatten().numpy() >= 0.
            u = torch.from_numpy(self.rng.random((4,5), dtype=np.float32))
            self.choices = sample(logits[0],u).numpy()
        return decode(self.choices)
