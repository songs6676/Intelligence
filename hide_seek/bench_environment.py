"""Measure full environment steps without neural inference or optimizer work."""
import argparse
import json
from pathlib import Path
from time import perf_counter
from warp_rooms import Rooms, torch, T, SUBSTEPS


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--worlds',type=int,default=4096)
    ap.add_argument('--batches',type=int,default=3)
    args=ap.parse_args()
    n=args.worlds
    if n<=0 or args.batches<=0:
        ap.error('Positive counts required')
    torch.set_num_threads(1)
    r=Rooms(n,True)
    seconds=[]
    for i in range(args.batches+1):
        seed=37000+i
        gen=torch.Generator(device='cuda').manual_seed(seed^0x85633)
        acts=torch.randint(11,(T,n,4,5),device='cuda',generator=gen,dtype=torch.uint8)
        acts[...,3:]=torch.randint(2,(T,n,4,2),device='cuda',generator=gen,dtype=torch.uint8)
        ties=torch.rand((T,n,4,2),device='cuda',generator=gen)
        torch.cuda.synchronize()
        start=perf_counter()
        r.start(seed)
        for t in range(T):
            r.step(acts[t],ties[t])
        torch.cuda.synchronize()
        dt=perf_counter()-start
        if r.error.any().item() or r.tick.item()!=T or not r.observation.isfinite().all().item():
            raise RuntimeError('Invalid environment batch, no report written')
        if i:
            seconds.append(dt)
    dst=Path(__file__).resolve().parent/'runs'/'environment_only'
    dst.mkdir(exist_ok=True)
    report=dict(device=torch.cuda.get_device_name(),worlds=n,steps=T,substeps=SUBSTEPS,
        policy='pre-generated uniform actions',warmup=1,seconds=seconds,
        env_steps_s=n*T*len(seconds)/sum(seconds))
    (dst/f'{n}.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(report)


if __name__=='__main__':
    main()
