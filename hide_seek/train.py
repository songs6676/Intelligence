"""Paired self-play pilots. One process per arm. Never feed scripted actions to PPO."""
import argparse
import os
import re
import sys
import time
import random
from concurrent.futures import ProcessPoolExecutor
os.environ['OPENBLAS_NUM_THREADS'] = '1'
os.environ['OMP_NUM_THREADS'] = '1'
import numpy as np
from arena import Arena, END, PREP, ROOT
from policy import BINS, REPEAT, features, decode, sample, Memory, infer_pair
from history import RUNS, record, dumps

try:
    import torch
except ModuleNotFoundError:
    # This workspace already provides PyTorch for Python 3.12. Keep the game standalone.
    sys.path.append(str(ROOT.parent / '.venv' / 'Lib' / 'site-packages'))
    import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(1)
T = END // REPEAT
START = PREP // REPEAT
TEST_MAPS = [1, 7, 9, 28]


class Net(nn.Module):
    def __init__(self, size, relative=False):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(size, 96), nn.Tanh(), nn.Linear(96, 96), nn.Tanh())
        self.relative = relative
        if relative:
            self.predict = nn.Sequential(nn.Linear(size, 48), nn.Tanh(), nn.Linear(48, 1))
        else:
            self.risk = nn.Linear(96, 1)
        self.actor = nn.Linear(97, sum(BINS))
        self.critic = nn.Linear(96, 1)

    def forward(self, x):
        h = self.body(x)
        logit = self.predict(x) if self.relative else self.risk(h)
        return (self.actor(torch.cat((h, logit), -1)), self.critic(h).squeeze(-1),
                logit.squeeze(-1))


class Team(nn.Module):
    def __init__(self, size, blue):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(size,96), nn.Tanh(), nn.Linear(96,96), nn.Tanh())
        if blue:
            self.predict = nn.Sequential(nn.Linear(size,96), nn.Tanh(), nn.Linear(96,1))
        self.actor = nn.Linear(96+int(blue),sum(BINS))
        # Do not let the large-scale team value regression swamp the actor.
        self.critic = nn.Sequential(nn.Linear(size,96), nn.Tanh(), nn.Linear(96,1))

    def forward(self,x):
        h=self.body(x)
        risk=None
        if hasattr(self,'predict'):
            risk=self.predict(x)
            h=torch.cat((h, risk.detach()),dim=1)
        return self.actor(h), self.critic(x).flatten(), risk


class Pair(nn.Module):
    def __init__(self, size):
        super().__init__()
        self.blue=Team(size,True)
        self.red=Team(size,False)


@torch.no_grad()
def episode(a, net, seed, sample_seed, capture=False, scripted=False):
    # World generation, tie-breaking, and action sampling have separate seeds.
    np.random.seed(seed)
    random.seed(seed)
    a.reset(seed)
    rng = np.random.default_rng(sample_seed)
    paired = isinstance(net,Pair)
    if paired:
        memory=Memory()
        params={k:v.numpy() for k,v in net.state_dict().items()}
    frames = [a.state()] if capture else []
    rows = []
    pulls, locks = 0, 0
    for i in range(T):
        if paired:
            x=memory.encode(a)
            logits, risk = infer_pair(params,x)
            choices, lp = sample(logits,rng)
            xt=torch.from_numpy(x)
            values=torch.cat((net.blue.critic(xt[:2]),net.red.critic(xt[2:]))).flatten()
        else:
            x = features(a, relative=net.relative)
            logits, values, risk = net(torch.from_numpy(x))
            choices, lp = sample(logits.numpy(), rng)
            risk=risk.numpy()
        reward = np.zeros(4)
        for _ in range(REPEAT):
            action=decode(choices)
            r,done=a.drive({},action,scripted_seekers=True) if scripted else a.step(action)
            reward += r / REPEAT
            pulls += bool(a.d.eq_active[:2].any())
            locks += bool(np.any(a.locks.obj_locked & (a.locks.which_locked < 2)))
            if capture:
                frames.append(a.state())
        # Label predicts a future observation from the current observation.
        rows.append((x, choices, lp, values.numpy(), reward, (a.local[2:, :2].any()),
                     risk))
    assert done and a.exposed+a.hidden == END-PREP
    x, choices, lp, values, reward, seen, risk = map(np.asarray, zip(*rows))
    advantage = np.empty_like(values)
    future = 0.
    next_value = 0.
    for j in reversed(range(T)):
        td = reward[j] + .98*next_value - values[j]
        future = td + .98*.95*future
        advantage[j] = future
        next_value = values[j]
    valid = np.ones_like(advantage, dtype=bool)
    valid[:START, 2:] = False  # seekers cannot act during preparation
    pursuit = np.broadcast_to(np.arange(T)[:, None] >= START, valid.shape)
    labels = np.broadcast_to(seen[:, None], valid.shape)
    # In the second configuration only the hiders train the exposure head.
    classify = pursuit & (np.arange(4)<2) if paired or net.relative else pursuit
    if scripted:
        valid[:,2:]=False
    data = [v[valid] for v in (x, choices, lp, advantage, advantage+values, labels, classify)]
    if paired:
        data.append(np.broadcast_to(np.arange(4)<2, valid.shape)[valid])
    truth = labels[START:, :2].ravel()
    pred = risk[START:, :2].ravel() >= 0
    matrix = np.bincount(2*truth.astype(int)+pred, minlength=4).reshape(2, 2)
    stats = dict(seed=int(seed), hidden=a.hidden/(END-PREP), blue_win=float(a.hidden>a.exposed),
                 grab_fraction=pulls/END, lock_fraction=locks/END, matrix=matrix.tolist())
    return data, stats, frames


def optimize_pair(net, optimizer, batch):
    x, choices, lp, adv, ret, labels, pursuit, blue = [
        torch.from_numpy(np.concatenate(part)) for part in zip(*batch)]
    losses=[]
    for role,team,mask in [('blue',net.blue,blue),('red',net.red,~blue)]:
        active=torch.where(mask)[0]
        if not len(active):
            continue
        adv[active]=(adv[active]-adv[active].mean())/(adv[active].std()+1e-6)
        for _ in range(4):
            for ids in active[torch.randperm(len(active))].split(512):
                logits, value, _=team(x[ids])
                parts=[torch.distributions.Categorical(logits=p) for p in logits.split(BINS,-1)]
                ratio=torch.exp(sum(p.log_prob(choices[ids,j]) for j,p in enumerate(parts))-lp[ids])
                aa=adv[ids]
                policy=-torch.minimum(ratio*aa,ratio.clamp(.8,1.2)*aa).mean()
                entropy=sum(p.entropy().mean() for p in parts)
                critic=F.smooth_l1_loss(value,ret[ids])
                opt=optimizer[role]
                opt.zero_grad()
                (policy+.25*critic-.012*entropy).backward()
                nn.utils.clip_grad_norm_(team.parameters(),.7)
                opt.step()
                losses.append([float(v.detach()) for v in (policy,critic,entropy)])
    # Update after PPO so that the policy ratio uses the old classifier for all epochs.
    # A rolling window keeps minority cases even in batches with no positive labels.
    bank=optimizer['bank']
    bank.append((x[pursuit],labels[pursuit]))
    del bank[:-12]
    samples=torch.cat([r[0] for r in bank])
    truth=torch.cat([r[1] for r in bank])
    pos,neg=torch.where(truth)[0],torch.where(~truth)[0]
    aux=[]
    if len(pos) and len(neg):
        for _ in range(24):
            ids=torch.cat([c[torch.randint(len(c),(192,))] for c in (pos,neg)])
            loss=F.binary_cross_entropy_with_logits(net.blue.predict(samples[ids]).flatten(),
                                                   truth[ids].float())
            optimizer['risk'].zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.blue.predict.parameters(),1.)
            optimizer['risk'].step()
            aux.append(loss.item())
    return dict(zip(('actor_loss','value_loss','entropy'),np.mean(losses,axis=0)),
                class_loss=float(np.mean(aux)) if aux else None)


def optimize(net, optimizer, batch):
    x, choices, lp, adv, ret, labels, pursuit = [
        torch.from_numpy(np.concatenate(part)) for part in zip(*batch)]
    adv = (adv-adv.mean())/(adv.std()+1.e-6)
    logged = []
    for _ in range(4):
        for ids in torch.randperm(len(x)).split(512):
            logits, value, risk = net(x[ids])
            parts = [torch.distributions.Categorical(logits=p) for p in logits.split(BINS, -1)]
            ratio = torch.exp(sum(p.log_prob(choices[ids, j]) for j,p in enumerate(parts))-lp[ids])
            a = adv[ids]
            policy = -torch.minimum(ratio*a, ratio.clamp(.8,1.2)*a).mean()
            critic = F.mse_loss(value, ret[ids])
            # Only pursuit samples contribute to the exposure classifier.
            valid = pursuit[ids]
            aux = F.binary_cross_entropy_with_logits(risk[valid], labels[ids][valid].float())
            entropy = sum(p.entropy().mean() for p in parts)
            if net.relative:
                loss = policy + .025*critic + 2*aux - .01*entropy
            else:
                loss = policy + .15*critic + .4*aux - .01*entropy
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), .5)
            optimizer.step()
            logged.append([float(v.detach()) for v in (policy, critic, aux, entropy)])
    return dict(zip(('actor_loss','value_loss','class_loss','entropy'), np.mean(logged, axis=0)))


def score(stats):
    matrix = np.sum([s['matrix'] for s in stats], axis=0)
    tn, fp, fn, tp = [int(v) for v in matrix.ravel()]
    avg = {k:float(np.mean([s[k] for s in stats]))
           for k in ['hidden','blue_win','grab_fraction','lock_fraction']}
    avg.update(confusion=matrix.tolist(), accuracy=(tp+tn)/matrix.sum(),
               precision=tp/max(1,tp+fp), recall=tp/max(1,tp+fn),
               f1=2*tp/max(1,2*tp+fp+fn), always_majority=max(tn+fp,tp+fn)/matrix.sum(),
               macro_f1=tp/max(1,2*tp+fp+fn)+tn/max(1,2*tn+fp+fn))
    return avg


_world = None


def rollout(job):
    global _world
    net, god, seed, sample_seed, capture, *extra = job
    if _world is None:
        _world = Arena()
    _world.god = god
    return episode(_world, net, seed, sample_seed, capture, *extra)


def paired_optimizer(net):
    return {'blue':torch.optim.Adam([p for n,p in net.blue.named_parameters()
                                     if not n.startswith('predict.')],lr=.00045,eps=1e-5),
            'red':torch.optim.Adam(net.red.parameters(),lr=.00045,eps=1e-5),
            'risk':torch.optim.Adam(net.blue.predict.parameters(),lr=.001),
            'bank':[]}


def restore(path, net, optimizer, config):
    saved=torch.load(path,map_location='cpu',weights_only=True)
    for k in ('variant','seed','paired','relative','repeat','end'):
        if config[k]!=saved['config'].get(k,False):
            raise ValueError(f'Checkpoint mismatch for {k}')
    n=saved['episode']
    if n%4 or n>=config['episodes']:
        raise ValueError('Resume at a batch boundary and specify a larger total episode count')
    net.load_state_dict(saved['model'])
    if config['paired']:
        for key in ('blue','red','risk'):
            optimizer[key].load_state_dict(saved['optimizer'][key])
        optimizer['bank']=saved['optimizer']['bank']
    else:
        optimizer.load_state_dict(saved['optimizer'])
    torch.set_rng_state(saved['torch_rng'])
    return n


def train(args, pool):
    folder = RUNS / args.run / args.variant
    start = time.monotonic()
    a = Arena()
    a.god = args.variant == 'god'
    torch.manual_seed(args.seed)
    if args.paired:
        net=Pair(Memory().encode(a).shape[1])
        optimizer=paired_optimizer(net)
    else:
        net = Net(features(a, args.relative).shape[1], args.relative)
        optimizer = torch.optim.Adam(net.parameters(), lr=.0005, eps=1.e-5)
    config = dict(vars(args), eval_maps=TEST_MAPS, repeat=REPEAT, end=END,
                  numpy=np.__version__, torch=str(torch.__version__))
    first=restore(args.resume,net,optimizer,config) if args.resume else 0
    config['start_episode']=first
    folder.mkdir(parents=True, exist_ok=False)
    (folder/'config.json').write_text(dumps(config), encoding='utf-8')

    def log(kind, n, **fields):
        obj = dict(kind=kind, episodes=n, steps=n*END, seconds=round(time.monotonic()-start, 2), **fields)
        with (folder/'metrics.jsonl').open('a', encoding='utf-8') as f:
            f.write(dumps(obj)+'\n')
        print(args.variant, dumps({k:v for k,v in obj.items() if k!='maps'}), flush=True)

    def checkpoint(n):
        suffix = f'{n*END:09}'
        state={k:(v if k=='bank' else v.state_dict()) for k,v in optimizer.items()} if args.paired else optimizer.state_dict()
        torch.save(dict(model=net.state_dict(), optimizer=state, episode=n,
                        config=config, torch_rng=torch.get_rng_state()), folder/f'checkpoint_{suffix}.pt')
        np.savez(folder/f'policy_{suffix}.npz', **{k:v.numpy() for k,v in net.state_dict().items()})
        results = []
        jobs = [(net, a.god, seed, seed, seed==1) for seed in TEST_MAPS]
        for _, stats, replay in pool.map(rollout, jobs):
            if replay:
                record(folder/f'eval_{suffix}.json.gz', replay, kind='eval', steps=n*END)
            results.append(stats)
        log('eval', n, maps=results, **score(results))

    checkpoint(first)
    for start_n in range(first, args.episodes, 4):
        suffix = f'{start_n*END:09}'
        np.savez(folder/f'policy_{suffix}.npz', **{k:v.numpy() for k,v in net.state_dict().items()})
        n = min(args.episodes, start_n+4)
        jobs = [(net, a.god, 1000+args.seed*1000+j, args.seed*100000+j, j==start_n+1, args.paired and j%4==0)
                for j in range(start_n+1, n+1)]
        batch, results = [], []
        for data, stats, frames in pool.map(rollout, jobs):
            if frames:
                record(folder/f'train_{suffix}.json.gz', frames, kind='train', steps=start_n*END)
            batch.append(data)
            results.append(stats)
        metrics = (optimize_pair if args.paired else optimize)(net,optimizer,batch)
        log('train', n, **score(results), **metrics)
        if n%args.every==0 or n==args.episodes:
            checkpoint(n)
    a.env.close()


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('variant', choices=['local','god'])
    parser.add_argument('--run', default='pilot')
    parser.add_argument('--resume', help='Checkpoint .pt to continue in a new run. --episodes is the total.')
    parser.add_argument('--episodes', type=int, default=32)
    parser.add_argument('--every', type=int, default=8)
    parser.add_argument('--seed', type=int, default=17)
    parser.add_argument('--workers', type=int, default=2, choices=[1,2,3,4])
    parser.add_argument('--relative', action='store_true')
    parser.add_argument('--paired', action='store_true', help='separate actors and 1/4 fixed red opponents')
    args = parser.parse_args()
    if not re.fullmatch('[a-zA-Z0-9_-]+', args.run) or args.every<4 or args.every%4 or args.episodes<1:
        parser.error('Use a new run name and a positive checkpoint interval divisible by 4')
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        train(args, pool)
