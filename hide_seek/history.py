"""Small, versioned match traces. Records simulation states, not captured pixels."""
from datetime import datetime
from pathlib import Path
import gzip
import json
import re
import shutil
from arena import ROOT

HISTORY = ROOT / 'history'
RUNS = ROOT / 'runs'


def dumps(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def record(path, frames, **extra):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.part')
    with gzip.open(tmp, 'wt', encoding='utf-8', compresslevel=3) as stream:
        stream.write(dumps(dict(version=1, frames=frames, **extra)))
    tmp.replace(path)


def save_game(frames):
    name = datetime.now().strftime('%Y%m%d-%H%M%S-%f')
    record(HISTORY / (name + '.json.gz'), frames, kind='manual')
    return name


def earlier_stages(source, dest, start):
    """Carry only immutable pre-resume exports, never stale updates past the checkpoint."""
    cfg = json.loads((dest/'config.json').read_text(encoding='utf-8'))
    stop = start * cfg['horizon']
    rows = []
    for log in ('earlier.jsonl','metrics.jsonl'):
        if not (source/log).exists():
            continue
        for line in (source/log).read_text(encoding='utf-8').splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row['episodes'] < start or (row['episodes']==start and row['kind'] in ('train','retry')):
                rows.append(line)
    (dest/'earlier.jsonl').write_text('\n'.join(rows)+'\n',encoding='utf-8')
    for path in source.iterdir():
        match = re.fullmatch(r'(?:(?:policy|inputs)_(\d+)\.npz|(?:train|eval)_(\d+)\.json\.gz|restarts_(\d+)\.json)',path.name)
        if match and int(match[1] or match[2] or match[3]) < stop:
            target = dest/path.name
            if not target.exists():
                # Successive rounds re-use immutable exports. Checkpoints and
                # new recordings are always written as distinct files.
                if cfg.get('random_teams') and not path.name.startswith('restarts_'):
                    try:
                        target.hardlink_to(path)
                        continue
                    except OSError:
                        pass  # Filesystem without hard links, or another volume.
                shutil.copyfile(path,target.with_suffix('.part'))
                target.with_suffix('.part').replace(target)
    for path in (source/'branches').glob('*.json.gz'):
        if int(path.name.split('_')[0])<stop:
            (dest/'branches').mkdir(exist_ok=True)
            shutil.copyfile(path,dest/'branches'/path.name)


def catalog():
    traces = {}
    summaries = {}
    batches = {}
    tests = {}
    switches = {}
    configs = {}
    for path in sorted(HISTORY.glob('*.json.gz'), reverse=True):
        name = path.name.split('.')[0]
        traces[name] = dict(title=f'我的对局 · {name[4:6]}/{name[6:8]} {name[9:11]}:{name[11:13]}:{name[13:15]}',
                            path=path, kind='manual')
    for path in sorted(RUNS.glob('*/*/*.json.gz'), reverse=True):
        run, variant = path.parts[-3:-1]
        if run not in tests:
            test = path.parent.parent / 'fixed-seekers.json'
            tests[run] = json.loads(test.read_text(encoding='utf-8')) if test.exists() else []
            mask_test = path.parent.parent / 'vision-switch.json'
            switches[run] = json.loads(mask_test.read_text(encoding='utf-8')) if mask_test.exists() else []
        stem = path.name.split('.')[0]
        key = f'{run}-{variant}-{stem}'
        if not re.fullmatch('[a-zA-Z0-9_-]+', key):
            continue
        if not re.fullmatch(r'(train|eval|fixed)_[0-9]+', stem):
            continue
        phase, steps = stem.split('_')
        checkpoint = path.parent / f'policy_{steps}.npz'
        if path.parent not in summaries:
            cfg = path.parent / 'config.json'
            configs[path.parent] = json.loads(cfg.read_text(encoding='utf-8')) if cfg.exists() else {}
            summaries[path.parent] = {}
            for metrics in (path.parent/'earlier.jsonl', path.parent/'metrics.jsonl'):
                if not metrics.exists():
                    continue
                for line in metrics.read_text(encoding='utf-8').splitlines():
                    try:
                        row = json.loads(line)
                    except json.JSONDecodeError:
                        continue  # A trainer may be writing the latest line.
                    if row['kind'] == 'eval':
                        summaries[path.parent][row['steps']] = row
                    elif row['kind']=='train' and row.get('matchups'):
                        # A training tape is named for the policy BEFORE this update.
                        c = configs[path.parent]
                        start = row['steps'] - c['workers']*c['horizon']
                        batches[path.parent,start] = dict(layouts=row['layouts'],matchups=row['matchups'])
        label = '局部' if variant == 'local' else '上帝'
        kind = {'eval':'同图评测','train':'训练实录','fixed':'固定对手'}[phase]
        title = {'study':'第二轮','pilot':'试训'}.get(run, run)
        cfg = configs[path.parent]
        if cfg.get('format') == 3:
            mode = {'random':'随机地图','balance':'均衡课程','subgame':'优先重试',
                    'uniform':'随机重试'}[cfg['curriculum']]
            series = '物理测试' if cfg.get('deterministic_physics') else ('' if cfg.get('evidence') else '试跑')
            if cfg.get('resume'):
                series = ' 续训 ' + run.split('Long')[-1] if 'Long' in run else ' 续训'
            unit = '等效局' if cfg.get('restart_ticks') else '局'
            title = f"Warp {cfg['seed']}{series} · {mode} · {int(steps)//cfg['horizon']:,} {unit}"
        elif cfg.get('format') == 2:
            title = f"自博弈 {cfg['seed']}{' 续训' if cfg.get('resume') else ''} · {int(steps)//cfg['horizon']:,} 局"
        elif re.fullmatch(r'teams\d+', run):
            title = '分队训练 ' + run[5:]
        elif re.fullmatch(r'teams\d+b', run):
            title = '续训 ' + run[5:-1]
        map_kind = cfg.get('map_kind','quadrant')
        if map_kind == 'rooms':
            title = ('随机房间 · 随机人数 · ' if cfg.get('random_teams') else '随机房间 · 2 对 2 · ') + title
        traces[key] = dict(title=f'{label} · {int(steps):,} 步 · {kind} · {title}',
                           map_kind=map_kind,random_teams=cfg.get('random_teams',False),
                           path=path, kind=phase, steps=int(steps), variant=variant,
                           metrics=summaries[path.parent].get(int(steps)) if phase=='eval' else None,
                           fixed=next((r for r in tests[run] if r['steps']==int(steps) and
                                       r['vision']==variant), None),
                           recurrent=cfg.get('format') in (2,3),
                           run=run, weights=checkpoint if checkpoint.exists() else None)
        if phase=='train' and (path.parent,int(steps)) in batches:
            traces[key]['batch']=batches[path.parent,int(steps)]
        if phase == 'eval':
            for result in switches[run]:
                if result['steps'] != int(steps) or result['trained_as'] != variant:
                    continue
                mask = result['vision']
                prefix = path.parent/'switch'/f'{int(steps)}_{mask}'
                traces[f'{run}-{variant}-switch-{mask}'] = dict(
                    title=f'{label}训练 · {title}', kind='switch', run=run, steps=int(steps),
                    trained_as=variant, variant=mask, fixed=result, path=prefix, recurrent=True,
                    map_kind=map_kind)
    for path in sorted(RUNS.glob('*/*/branches/*_first.json.gz'),reverse=True):
        run,variant=path.parts[-4:-2]
        steps,cut,_=path.name.split('_')
        other=path.with_name(f'{steps}_{cut}_again.json.gz')
        base=traces.get(f'{run}-{variant}-train_{steps}')
        if not base or not other.exists():
            continue
        cfg=configs[path.parent.parent]
        mode='优先重试' if cfg['curriculum']=='subgame' else '随机重试'
        if cfg.get('map_kind')=='rooms':
            mode='随机房间 · '+mode
        label='局部' if variant=='local' else '全图'
        key=f'{run}-{variant}-branch-{steps}-{cut}'
        for side,file in [('first',path),('again',other)]:
            traces[key+'-'+side]=dict(kind='branch',run=run,path=file,variant=variant,
                steps=int(steps),cut=int(cut),side=side,recurrent=True,pair=key+'-again',
                updated=int(steps)+cfg['workers']*cfg['horizon'],
                title=f"{mode} · {label} {cfg['seed']} · 第 {cut} 步 · {int(steps):,} 训练步")
    # These checkpoints have measured results but no matching video. They
    # belong in the playable roster only, never in the replay timeline.
    for seed in (17, 43):
        weights = RUNS / 'parallel02' / f'{seed}-512' / 'policy.npz'
        if weights.is_file():
            traces[f'parallel02-{seed}-512'] = dict(kind='live', variant='local',
                title=f'优先重试 · 512 并行 · 局部 {seed}', weights=weights, recurrent=True)
    return traces
