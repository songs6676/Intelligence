"""Local launcher for paired Warp experiments. No training on import."""
import argparse
from pathlib import Path
import re
import subprocess
import sys

BASE = Path(__file__).resolve().parent
RUNS = BASE/'runs'


def latest(root, seed, map_kind='quadrant'):
    prefix = f'warpRooms{seed}balanceLong' if map_kind=='rooms' else f'warp{seed}balanceLong'
    versions, pairs = [], []
    for folder in root.glob(prefix+'*'):
        suffix = folder.name[len(prefix):]
        if not suffix.isdigit():
            continue
        version = int(suffix)
        versions.append(version)
        for file in (folder/'local').glob('checkpoint_*.pt'):
            match = re.fullmatch(r'checkpoint_(\d+)\.pt', file.name)
            other = folder/'god'/file.name
            if match and other.is_file() and min(file.stat().st_size,other.stat().st_size):
                pairs.append((int(match[1])//80,version,folder))
    if not pairs:
        if map_kind=='rooms':
            return None, 0, root/f'{prefix}{max(versions,default=0)+1:02}'
        raise ValueError(f'种子 {seed} 没有成对的续训存档')
    count, _, src = max(pairs)
    return src, count, root/f'{prefix}{max(versions)+1:02}'


def plan(root, seed, total, map_kind='quadrant'):
    src, count, dest = latest(root, seed, map_kind)
    if total <= count or total % 1024:
        raise ValueError(f'种子 {seed} 目标局数应大于 {count}，且为 1024 的整数倍')
    return src, count, total, dest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--seed', choices=['17','43','both'])
    p.add_argument('--map-kind', choices=['quadrant','rooms'], default='quadrant')
    p.add_argument('--total', type=int)
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    seed = args.seed
    if args.map_kind=='rooms':
        print('随机房间 · 2 至 4 个房间 · 双方各 1 至 2 人，四种阵容等量随机 · 两组视野共享开局')
    if seed is None:
        for s in (17,43):
            src, count, _ = latest(RUNS,s,args.map_kind)
            print(f'种子 {s}  局部和全图各 {count:,} 局  {src.name if src else "从零开始"}')
        seed = 'both' if args.dry_run else input('训练种子  17 / 43 / both（回车选 both） > ').strip() or 'both'
    if seed not in ('17','43','both'):
        raise ValueError('种子可选 17、43 或 both')
    seeds = [17,43] if seed=='both' else [int(seed)]
    current = [latest(RUNS,s,args.map_kind)[1] for s in seeds]
    minimum, maximum = min(current), max(current)
    default = maximum if minimum < maximum else maximum+32768
    total = args.total
    if total is None:
        total = default if args.dry_run else int(input(f'每种视野的累计目标局数（回车选 {default}） > ').strip() or default)
    if total <= 0 or total < maximum or total % 1024:
        raise ValueError(f'请输入不小于 {maximum} 的 1024 整数倍')
    for s,n in zip(seeds,current):
        if total==n:
            print(f'种子 {s} 已达到目标，跳过。')
            continue
        src, n, total, dest = plan(RUNS,s,total,args.map_kind)
        args_train = [sys.executable,'-u','train_quadrant.py','--backend','warp','--worlds','1024',
                      '--curriculum','balance','--mini-chunks','1024','--seed',str(s),
                      '--map-kind',args.map_kind,'--run',dest.name,
                      '--episodes',str(total),'--every','4096']
        if args.map_kind=='rooms':
            args_train.append('--random-teams')
            if not args.dry_run:
                from room_control import LOGS, running, wait_if_paused
                if LOGS.is_dir() and running(LOGS):
                    wait_if_paused(LOGS,f'Seed {s} / {n:,} episodes')
                    args_train.append('--room-supervision')
        if src:
            args_train.extend(['--resume',str(src.relative_to(BASE))])
        print(f'种子 {s}  每种视野 {n:,} → {total:,} 局  新存档 {dest}',flush=True)
        if args.dry_run:
            print(subprocess.list2cmdline(args_train))
            continue
        subprocess.run(args_train,cwd=BASE,check=True)
        print('已完成训练。开始在固定的 32 张图上评测。',flush=True)
        subprocess.run([sys.executable,'-u','exam.py','--run',dest.name,
                        '--first-map','9001','--maps','32','--workers','9'],cwd=BASE,check=True)
        print(f'评测结果  {dest/"fixed-seekers.json"}',flush=True)
        if args.map_kind == 'rooms':
            from prune_checkpoints import prune
            try:
                count, freed = prune(dest)
                print(f'保留起点、终点及引用的检查点，移除 {count} 个中间检查点，释放 {freed/2**20:.1f} MiB',flush=True)
            except Exception as error:
                print(f'检查点清理未完成，训练结果仍已保存：{error}',flush=True)


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        print('已中断。下次会从双方最近一次完整保存的进度恢复。')
        raise SystemExit(130)
    except (ValueError, subprocess.CalledProcessError) as error:
        raise SystemExit(str(error))
