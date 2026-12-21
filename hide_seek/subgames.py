"""One-generation subgame curriculum for shared recurrent self-play.

Each fresh rollout bank supplies two batches of continuations, totalling exactly
80 new steps per world. No recorded action, reward or PPO target is reused.
"""
from recurrent import torch,CHUNK,HIDDEN
from ppo import advance,initial_states
from quadrant import T,PREP

MODES=('subgame','uniform')


def priority(before,after):
    """Approximate SACL eq. 10. Express both teams' estimates in blue units."""
    def teams(v):
        v=v.reshape(-1,2,2).mean(-1)
        return torch.stack((v[:,0],-v[:,1]),dim=1)
    a,b=teams(before),teams(after)
    return (b-a).mean(1).square()+b.var(1,unbiased=False)


def probabilities(scores,mode):
    if mode not in MODES:
        raise ValueError(mode)
    n=scores.numel()
    if mode=='uniform':
        return torch.full_like(scores,1/n)
    # Mix with a small uniform component for support and degenerate scores.
    adjusted=scores+1.e-8
    return .1/n+.9*adjusted/adjusted.sum()


class Bank:
    cuts=(20,60)

    def __init__(self,mode):
        assert mode in MODES and sum(T-k for k in self.cuts)==T
        assert all(k%CHUNK==0 for k in self.cuts)
        self.mode=mode
        self.scenes={}
        self.draws={}
        self.tape=None
        self.examples={}

    def save(self,k,rooms):
        self.scenes[k]=rooms.checkpoint()

    def before_update(self,x,value):
        self.x=x
        self.values={k:value[k].clone() for k in self.cuts}

    @torch.no_grad()
    def choose(self,sampler,generator):
        # Rebuild both memories with the updated networks, once per source.
        # Roll only through the prefix. No future observations enter a state.
        model=sampler.model
        actor=self.x.new_zeros(2,1,self.x.shape[1],HIDDEN)
        critic=torch.zeros_like(actor)
        for i in range(0,max(self.cuts)+1,CHUNK):
            if i in self.cuts:
                value,_=advance(model.critic,self.x[i:i+1],critic)
                after=value.flatten()*model.value_scale
                scores=priority(self.values[i],after)
                if not torch.isfinite(scores).all():
                    raise FloatingPointError('Non-finite restart priorities')
                prob=probabilities(scores,self.mode)
                ids=torch.multinomial(prob,len(prob),replacement=True,generator=generator)
                players=(4*ids[:,None]+torch.arange(4,device=ids.device)).flatten()
                self.draws[i]=(ids,actor.index_select(2,players),critic.index_select(2,players),
                               scores,prob)
            if i<max(self.cuts):
                seg=self.x[i:i+CHUNK]
                _,actor=advance(model.actor,seg,actor,sampler.god)
                _,critic=advance(model.critic,seg,critic)

    @torch.no_grad()
    def collect(self,sampler,rooms,seed):
        from warp_rollout import snapshot
        n=rooms.n
        device=self.x.device
        rng=torch.Generator(device=device).manual_seed(seed ^ 0x19C038F1)
        self.choose(sampler,rng)
        # Independent policy draws, even for multiple copies of one source.
        rng.manual_seed(seed ^ 0x4ED2BA86)
        draws=torch.rand((T,n*4,5),device=device,generator=rng)
        ties=torch.rand((T,n,4,2),device=device,generator=rng)
        x=torch.empty_like(self.x)
        moves=torch.empty((T,n*4,5),dtype=torch.uint8,device=device)
        logp=x.new_empty(T,n*4)
        events=x.new_empty(T,n,8)
        hidden,starts,reports=[],[],[]
        j=0
        for k in self.cuts:
            ids,actor,critic,scores,prob=self.draws[k]
            rooms.restore(self.scenes[k],ids)
            if not torch.allclose(rooms.observation,self.x[k].reshape(n,4,-1)[ids],atol=1e-5,rtol=0):
                raise RuntimeError(f'State restoration failed at step {k}')
            starts.append((k,critic))
            sampler.state.copy_(actor)
            start=j
            sample=[]
            for tick in range(k,T):
                if tick%CHUNK==0:
                    hidden.append(sampler.state.clone())
                sampler.obs[0].copy_(rooms.observation.view(4*n,-1))
                x[j].copy_(sampler.obs[0])
                sampler.draws.copy_(draws[j])
                if sampler.graph:
                    sampler.graph.replay()
                    out=sampler.outputs
                else:
                    out=sampler._forward()
                moves[j].copy_(out[0])
                logp[j].copy_(out[1])
                events[j].copy_(rooms.step(moves[j].view(n,4,5),ties[j]))
                if self.tape is not None:
                    sample.append(snapshot(rooms))
                j+=1
            if rooms.error.any() or rooms.tick.item()!=T:
                raise RuntimeError(f'Invalid subgame at step {k}')
            chase=events[start+max(0,PREP-k):j]
            if self.tape is not None:
                # First draw is fixed in advance, independent of the outcome.
                idx=ids[0].item()
                old=torch.stack([frame[idx] for frame in self.tape])
                new=torch.cat((old[:k+1],torch.stack(sample)))
                self.examples[k]=(idx,rooms.walls[0].cpu().numpy(),old.cpu().numpy(),new.cpu().numpy())
            reports.append(dict(tick=k,steps=T-k,distinct=ids.unique().numel(),
                                source_score=scores.mean().item(),drawn_score=scores[ids].mean().item(),
                                max_probability=prob.max().item(),hidden=1.-chase[:,:,4].mean().item(),
                                source_indices=ids.cpu().tolist()))
        if j!=T or not all(z.isfinite().all() for z in (x,events,logp)):
            raise RuntimeError('Invalid subgame rollout')
        seen=events[:,:,4].repeat_interleave(4,dim=1)
        data=(x,moves,logp,events[:,:,:4].reshape(T,n*4),seen,initial_states(hidden))
        return data,starts,reports

    def export(self,folder,steps,seed,god):
        from warp_rollout import render_tape
        from history import record
        for cut,(idx,walls,old,new) in self.examples.items():
            for side,arr in [('first',old),('again',new)]:
                frames=render_tape(arr,walls,seed+idx,god)
                record(folder/'branches'/f'{steps:09}_{cut}_{side}.json.gz',frames,
                       kind='branch',side=side,cut=cut,source_index=idx,steps=steps)
