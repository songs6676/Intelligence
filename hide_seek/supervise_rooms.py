"""Continuously train both random-room seeds and stop on a genuine error."""
import json
import msvcrt
import os
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime

from continue_warp import BASE, RUNS, latest

LOGS = RUNS / 'room-supervision'
INTERVAL = 32768
RESERVE = 2 * 1024**3


def say(message):
    print(f'{datetime.now().isoformat(timespec="seconds")} {message}', flush=True)


def size(path):
    return sum(f.stat().st_size for f in path.rglob('*') if f.is_file())


def main():
    LOGS.mkdir(exist_ok=True)
    with (LOGS/'supervisor.lock').open('a+b') as lock:
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            raise SystemExit('已有随机房间训练监督进程')
        while True:
            states = {s: latest(RUNS, s, 'rooms') for s in (17, 43)}
            seed = min(states, key=lambda s: (states[s][1], s))
            source, current, dest = states[seed]
            other = states[43 if seed == 17 else 17][1]
            target = other if current < other else current + INTERVAL
            # A new run copies the previous exported stages and creates new
            # checkpoints. Keep enough room for the copy plus one interval.
            required = RESERVE + (size(source) if source else 0) + 512*1024**2
            free = shutil.disk_usage(BASE).free
            if free < required:
                raise SystemExit(f'磁盘空间不足，剩余 {free/1024**3:.2f} GiB，'
                                 f'开始下一轮至少需要 {required/1024**3:.2f} GiB')
            stamp = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
            logfile = LOGS/f'{stamp}-{seed}-{target}.log'
            args = [sys.executable, '-u', 'continue_warp.py', '--map-kind', 'rooms',
                    '--seed', str(seed), '--total', str(target)]
            state = dict(seed=seed, current=current, target=target,
                         output=str(dest), log=str(logfile), started=stamp,
                         supervisor_pid=os.getpid())
            tmp = LOGS/'status.tmp'
            tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding='utf-8')
            tmp.replace(LOGS/'status.json')
            say(f'种子 {seed} 每种视野 {current:,} → {target:,} 局，日志 {logfile.name}')
            with logfile.open('x', encoding='utf-8', buffering=1) as log:
                result = subprocess.run(args, cwd=BASE, stdout=log, stderr=subprocess.STDOUT)
            if result.returncode:
                raise SystemExit(f'训练或评测退出码 {result.returncode}，检查 {logfile}')
            folder, completed, _ = latest(RUNS, seed, 'rooms')
            if completed != target or folder != dest:
                raise SystemExit('最终成对检查点缺失或不匹配')
            report = json.loads((folder/'fixed-seekers.json').read_text(encoding='utf-8'))
            for view in ('local','god'):
                if not any(r['steps'] == target*80 and r['vision'] == view and
                           r['maps'] == 32 and r['first_map'] == 9001 for r in report):
                    raise SystemExit(f'最终评测缺失 {view}')
            say(f'种子 {seed} 的训练、检查点和 32 图评测完成')


if __name__ == '__main__':
    try:
        main()
    except KeyboardInterrupt:
        say('监督已中断，可从最近完整成对检查点继续')
        raise SystemExit(130)
