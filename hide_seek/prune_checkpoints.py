"""Remove redundant completed Warp checkpoints while retaining replay exports."""
import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re

BASE = Path(__file__).resolve().parent
RUNS = BASE/'runs'
LOG = RUNS/'checkpoint-cleanup.jsonl'
# Required by compare_balance.py to reproduce the 61,440-episode trials.
PINNED = {'checkpoint_004915200.pt'}


def referenced():
    names = set(PINNED)
    for folder in (BASE, BASE.parent):
        for pattern in ('*.py', '*.md'):
            for file in folder.glob(pattern):
                for name in re.findall(r'checkpoint_\d{9}\.pt',
                                       file.read_text(encoding='utf-8', errors='replace')):
                    names.add(name)
    return names


def candidates(folder):
    """Only completed, paired format-3 runs with archived policy and replay."""
    folder = Path(folder)
    if folder.parent.resolve() != RUNS.resolve() or folder.is_symlink():
        raise ValueError('Unexpected run directory')
    if not re.fullmatch(r'warp(?:Rooms)?(?:17|43)[A-Za-z0-9_-]+', folder.name):
        return []
    configs = [folder/view/'config.json' for view in ('local','god')]
    report = folder/'fixed-seekers.json'
    if not all(p.is_file() for p in configs) or not report.is_file():
        return []
    cfg = [json.loads(p.read_text(encoding='utf-8')) for p in configs]
    if any(c.get('format') != 3 for c in cfg):
        return []
    if cfg[0]['episodes'] != cfg[1]['episodes'] or cfg[0]['horizon'] != cfg[1]['horizon']:
        return []
    target = cfg[0]['episodes']*cfg[0]['horizon']
    results = json.loads(report.read_text(encoding='utf-8'))
    if not all(any(x.get('steps') == target and x.get('vision') == v for x in results)
               for v in ('local','god')):
        return []
    files = [{p.name for p in (folder/view).glob('checkpoint_*.pt')
              if re.fullmatch(r'checkpoint_\d{9}\.pt', p.name) and
              p.is_file() and not p.is_symlink()} for view in ('local','god')]
    paired = sorted(files[0] & files[1])
    if len(paired) < 3 or paired[-1] != f'checkpoint_{target:09}.pt':
        return []
    keep = referenced() | {paired[0], paired[-1]}
    remove = []
    for name in paired:
        if name in keep:
            continue
        suffix = name[len('checkpoint_'):-len('.pt')]
        if not all((folder/v/f'policy_{suffix}.npz').is_file() and
                   (folder/v/f'eval_{suffix}.json.gz').is_file() for v in ('local','god')):
            continue
        remove.extend(folder/v/name for v in ('local','god'))
    return remove


def prune(folder):
    files = candidates(folder)
    removed = 0
    for file in files:
        if file.is_symlink() or file.resolve().parent != file.parent.resolve():
            raise RuntimeError(f'Unexpected path: {file}')
        stat = file.stat()
        with file.open('rb') as stream:
            digest = hashlib.file_digest(stream, 'sha256').hexdigest()
        entry = dict(time=datetime.now().isoformat(timespec='seconds'),
                     path=str(file.relative_to(RUNS)), bytes=stat.st_size, sha256=digest)
        with LOG.open('a', encoding='utf-8') as log:
            log.write(json.dumps(entry,ensure_ascii=False)+'\n')
            log.flush()
        if file.stat().st_size != stat.st_size or file.stat().st_mtime_ns != stat.st_mtime_ns:
            raise RuntimeError(f'Checkpoint changed during cleanup: {file}')
        file.unlink()
        removed += stat.st_size
    return len(files), removed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--apply', action='store_true')
    args = parser.parse_args()
    targets = [f for folder in RUNS.glob('warp*') if folder.is_dir()
               for f in candidates(folder)]
    print(f'{len(targets)} checkpoints, {sum(f.stat().st_size for f in targets)/2**30:.2f} GiB')
    if args.apply:
        count = total = 0
        for folder in RUNS.glob('warp*'):
            if folder.is_dir():
                n,b = prune(folder)
                count += n
                total += b
        print(f'Removed {count} checkpoints, {total/2**30:.2f} GiB')


if __name__ == '__main__':
    main()
