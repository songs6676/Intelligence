"""Batched recurrent PPO. CPU arenas return only observation rows, actions and events."""
import numpy as np
from recurrent import torch, nn, F, HIDDEN, CHUNK, sample, distribution
from quadrant import T, PREP, WIDTH

GAMMA, LAMBDA, CLIP = .998, .95, .2
EPOCHS, MINI_CHUNKS = 4, 256


def gae(rewards, values):
    out = torch.empty_like(values)
    future = next_value = 0.
    for i in reversed(range(len(values))):
        future = rewards[i] + GAMMA*next_value - values[i] + (GAMMA*LAMBDA)*future
        out[i], next_value = future, values[i]
    return out


def chunks(x):
    # [time, agent, ...] -> [10, segment * agent, ...], never join two agents.
    return x.reshape(T//CHUNK,CHUNK,*x.shape[1:]).transpose(0,1).flatten(1,2)


def initial_states(states):
    return torch.cat(states, dim=2)  # [h/c, 1, segment * agent, hidden]


class Sampler:
    """Replay a static CUDA graph for repeated one-step inference at a fixed batch size."""
    @torch.no_grad()
    def __init__(self, model, god, count, graph=True):
        self.model, self.god = model, god
        dev = model.value_scale.device
        self.obs = torch.zeros((1, count*4, WIDTH), device=dev)
        self.draws = torch.zeros((count*4, 5), device=dev)
        self.state = torch.zeros(2, 1, count*4, HIDDEN, device=dev)
        self.graph = None
        if graph and dev.type == 'cuda':
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(4):
                    self._forward()
            torch.cuda.current_stream().wait_stream(stream)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                self.outputs = self._forward()
            self.state.zero_()

    def _forward(self):
        logits, new, h = self.model.actor(self.obs, tuple(self.state), self.god)
        self.state.copy_(torch.stack(new))
        action = sample(logits[0],self.draws)
        absent = self.obs[0,:,9:10]<0
        action[:,:3].masked_fill_(absent,5)
        action[:,3:].masked_fill_(absent,0)
        lp, _ = distribution(logits[0],action)
        pred = self.model.probe(h[0]).flatten()
        return action.to(torch.uint8),lp,pred

    @torch.no_grad()
    def collect(self, worlds, seeds, capture=False):
        n = len(seeds)
        assert n*4 == self.obs.shape[1]
        self.state.zero_()
        x = self.obs.new_empty(T,4*n,WIDTH)
        moves = torch.empty((T,4*n,5), dtype=torch.uint8, device=x.device)
        logp = x.new_empty(T,4*n)
        pred = torch.empty_like(logp)
        events = np.empty((T,n,8),np.float32)
        draws = torch.from_numpy(np.stack([np.random.default_rng(seed).random(
            (T,4,5),dtype=np.float32) for seed in seeds],1)).to(x.device).reshape(T,4*n,5)
        states = []
        obs = worlds.start(seeds, self.god, capture)
        for i in range(T):
            if i % CHUNK == 0:
                states.append(self.state.clone())
            # obs aliases shared worker memory until the next worlds.step().
            self.obs.view(n,4,WIDTH).copy_(torch.from_numpy(obs))
            x[i].copy_(self.obs[0])
            self.draws.copy_(draws[i])
            if self.graph:
                self.graph.replay()
                outputs = self.outputs
            else:
                outputs = self._forward()
            moves[i],logp[i],pred[i] = outputs
            events[i] = worlds.step(moves[i].cpu().numpy().reshape(n,4,5))
        rewards = torch.as_tensor(events[:,:,:4],device=x.device).reshape(T,n*4)
        if not (x[PREP+1,:,10] > x[0,:,10]).all().item():
            raise RuntimeError('Simulation clock did not advance in the policy inputs')
        seen = torch.as_tensor(events[:,:,4],device=x.device).repeat_interleave(4,dim=1)
        data = (x,moves,logp,rewards,seen,initial_states(states))
        stats = summarize(seeds,events,pred.cpu().numpy().reshape(T,n,4))
        return data, stats, worlds.trace() if capture else None


def summarize(seeds, events, pred,present=None):
    stats = []
    for j, seed in enumerate(seeds):
        found = events[PREP:,j,4].astype(int)
        blue = 2 if present is None else int(present[j,:2].sum())
        truth = np.repeat(found,blue)
        guess = (pred[PREP:,j,:blue].reshape(-1) >= 0).astype(int)
        matrix = np.bincount(2*truth+guess,minlength=4).reshape(2,2)
        hidden = 1.-found.mean()
        # Team-level sight retention, not proof of tracking a particular individual.
        edges = np.diff(np.r_[0,found,0])
        streak = np.max(np.where(edges==-1)[0]-np.where(edges==1)[0], initial=0)
        stats.append(dict(seed=int(seed),hidden=float(hidden),blue_win=float(hidden>.5),
                          grab_fraction=float(events[:,j,5].mean()),
                          lock_fraction=float(events[:,j,6].mean()),
                          box_prep_m=float(events[PREP-1,j,7]),
                          first_seen_s=float(found.argmax()*.075) + .075 if found.any() else None,
                          never_seen=int(not found.any()), longest_view_s=float(streak*.075),
                          matrix=matrix.tolist()))
        if present is not None:
            stats[-1]['matchup']=f'{blue}v{present[j,2:].sum()}'
    return stats


@torch.no_grad()
def advance(net,seg,state,god=False):
    """Run a recurrent block with bounded attention workspace."""
    if seg.shape[1]<=2048:
        v,h,_=net(seg,tuple(state),god)
        return v,torch.stack(h)
    vs,carry = [],[]
    for block,hs in zip(seg.split(2048,1),state.split(2048,2),strict=True):
        val,h,_ = net(block,tuple(hs.contiguous()),god)
        vs.append(val)
        carry.append(torch.stack(h))
    return torch.cat(vs,1),torch.cat(carry,2)


def split_gae(rewards,values,lengths):
    # A terminal in one continuation MUST NOT bootstrap from the next one.
    return torch.cat([gae(r,v) for r,v in zip(rewards.split(lengths),values.split(lengths),strict=True)])


@torch.no_grad()
def targets(model, x, rewards,starts=None,bank=None):
    states,values = [],[]
    if starts is None:
        starts=[(0,x.new_zeros(2,1,x.shape[1],HIDDEN))]
    lengths=[T-offset for offset,_ in starts]
    for seq,(_,state) in zip(x.split(lengths),starts,strict=True):
        for seg in seq.split(CHUNK):
            states.append(state)
            v,state=advance(model.critic,seg,state)
            values.append(v.squeeze(-1))
    value = torch.cat(values)*model.value_scale
    if bank is not None:
        bank.before_update(x,value)
    adv = split_gae(rewards,value,lengths)
    returns = value + adv
    # Smooth scale of the regression targets, in physical reward units.
    model.value_scale.lerp_(returns.square().mean().sqrt().clamp_min(1.), .02)
    return adv, returns/model.value_scale, initial_states(states)


def optimizer(model):
    return torch.optim.Adam(model.parameters(), lr=3e-4, eps=1e-5, weight_decay=1e-6,
                            fused=model.value_scale.is_cuda)


def update(model, opt, data, god, generator, mini_chunks=MINI_CHUNKS,*,starts=None,bank=None):
    x, act, old_lp, rewards, seen, actor_h = data
    adv, ret, critic_h = targets(model, x, rewards,starts,bank)
    blue = x[...,9] > .5
    offsets=[0] if starts is None else [offset for offset,_ in starts]
    chase = torch.cat([torch.arange(i,T,device=x.device) for i in offsets])[:,None] >= PREP
    active = (blue | chase).float()
    probe = (blue & chase).float()
    avg = (adv*active).sum()/active.sum()
    adv = (adv-avg)/(((adv-avg).square()*active).sum()/active.sum()+1e-8).sqrt()
    x,act,old_lp,adv,ret,seen,active,probe = map(chunks,(x,act,old_lp,adv,ret,seen,active,probe))
    stats = []
    for _ in range(EPOCHS):
        order = torch.randperm(x.shape[1],generator=generator,device=x.device)
        for idx in order.split(mini_chunks):
            z = x[:,idx]
            logits,_,h = model.actor(z, tuple(actor_h[:,:,idx]), god)
            value,_,_ = model.critic(z,tuple(critic_h[:,:,idx]))
            logprob,entropy = distribution(logits,act[:,idx])
            diff = logprob-old_lp[:,idx]
            ratio = diff.exp()
            weight = active[:,idx]
            weight = weight / weight.sum().clamp_min(1)
            a = adv[:,idx]
            policy = -(weight*torch.minimum(ratio*a,ratio.clamp(1-CLIP,1+CLIP)*a)).sum()
            loss_v = (weight*(value.squeeze(-1)-ret[:,idx]).square()).sum()
            ent = (weight*entropy).sum()
            # No target labels or probe gradients in the observation / policy path.
            risk = model.probe(h.detach()).squeeze(-1)
            bce = F.binary_cross_entropy_with_logits(risk,seen[:,idx], reduction='none')
            aux = (probe[:,idx]*bce).sum()/probe[:,idx].sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            (policy + .5*loss_v - .01*ent + aux).backward()
            nn.utils.clip_grad_norm_(model.actor.parameters(),5.)
            nn.utils.clip_grad_norm_(model.critic.parameters(),5.)
            nn.utils.clip_grad_norm_(model.probe.parameters(),5.)
            opt.step()
            kl = (weight*(ratio-1-diff)).sum()
            stats.append(torch.stack([policy,loss_v,ent,aux,kl]).detach())
    result = torch.stack(stats).mean(0).cpu().numpy()
    if not np.isfinite(result).all():
        raise FloatingPointError('Non-finite PPO metrics')
    return dict(zip(('actor_loss','value_loss','entropy','class_loss','approx_kl'),result.tolist()))
