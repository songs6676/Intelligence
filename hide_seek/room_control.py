"""Cooperative pause at a complete pair of random-room checkpoints."""
from pathlib import Path
import subprocess
import sys
import time

BASE = Path(__file__).resolve().parent
LOGS = BASE/'runs'/'room-supervision'


def running(directory):
    """Probe the same one-byte lock as supervise_rooms, even after a crash."""
    import msvcrt
    with (directory/'supervisor.lock').open('a+b') as lock:
        try:
            msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        except OSError:
            return True
        msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)
        return False


def wait_if_paused(directory, position):
    request = directory/'pause.request'
    if not request.exists():
        return
    ack = directory/'paused.txt'
    tmp = directory/'paused.tmp'
    tmp.write_text(position,encoding='utf-8')
    tmp.replace(ack)
    print('Paused:',position,flush=True)
    try:
        while request.exists():
            time.sleep(1)
    finally:
        ack.unlink(missing_ok=True)
    print('Resuming:',position,flush=True)


def control(action,directory):
    directory.mkdir(parents=True,exist_ok=True)
    request = directory/'pause.request'
    ack = directory/'paused.txt'
    if action=='pause':
        if not running(directory):
            print('当前没有运行中的随机房间训练监督进程。')
            return
        request.touch()
        print('已请求暂停。等待两组存档写完，若正在评测则等本轮结束。关闭此窗口仍然有效。')
        while request.exists():
            if not running(directory):
                print('监督进程已退出，请查看 runs/room-supervision 中的最新日志。')
                return
            try:
                saved = ack.read_text(encoding='utf-8')
            except FileNotFoundError:
                time.sleep(1)
                continue
            print('已暂停。',saved)
            return
        print('暂停请求已取消。')
        return
    if action!='resume':
        raise ValueError('Use pause or resume')
    request.unlink(missing_ok=True)
    if running(directory):
        print('已允许继续训练，沿用当前监督进程。')
        return
    ack.unlink(missing_ok=True)
    log = directory/'supervisor.log'
    with log.open('ab') as writer:
        process = subprocess.Popen([sys.executable,'-B','-u','supervise_rooms.py'],
            cwd=BASE,stdin=subprocess.DEVNULL,stdout=writer,stderr=subprocess.STDOUT,
            creationflags=subprocess.CREATE_NO_WINDOW)
    for _ in range(50):
        time.sleep(.2)
        if running(directory):
            print('后台监督已启动，将从最近的成对存档继续。')
            return
        if process.poll() is not None:
            break
    raise SystemExit(f'未确认监督进程启动，请查看 {log}')


if __name__=='__main__':
    control(sys.argv[1],LOGS)
