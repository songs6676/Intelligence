"""Local, one match per browser tab. No file serving outside the allowlist."""
import argparse
import asyncio
import json
import secrets
import time
import socket
import webbrowser
from http import HTTPStatus

from websockets.asyncio.server import serve
from websockets.exceptions import ConnectionClosed
from websockets.datastructures import Headers
from websockets.http11 import Response

from history import catalog, save_game, dumps
from policy import Policy
from arena import Arena, HZ, END, ROOT

THREE = ROOT / 'node_modules/three'
FILES = {
    '/': ROOT / 'web/index.html',
    '/game.js': ROOT / 'web/game.js',
    '/motion.js': ROOT / 'web/motion.js',
    '/settings.js': ROOT / 'web/settings.js',
    '/scene.js': ROOT / 'web/scene.js',
    '/style.css': ROOT / 'web/style.css',
    '/three.module.min.js': THREE / 'build/three.module.min.js',
    '/three.core.min.js': THREE / 'build/three.core.min.js',
    '/RoundedBoxGeometry.js': THREE / 'examples/jsm/geometries/RoundedBoxGeometry.js',
}
TYPES = {'.js': 'text/javascript', '.html': 'text/html', '.css': 'text/css'}


def http(socket, req):
    path = req.path.partition('?')[0]
    if path == '/match':
        return None
    if path == '/catalog' or path.startswith('/replays/'):
        traces = catalog()
        headers = Headers({'Content-Type': 'application/json; charset=utf-8', 'Cache-Control': 'no-store'})
        if path == '/catalog':
            body = dumps({k:dict({attr:v for attr,v in item.items() if attr not in ('weights','path')},
                                 playable=bool(item.get('weights')))
                          for k,item in traces.items()}).encode('utf-8')
        else:
            key, _, room = path[len('/replays/'):].partition('/')
            entry = traces.get(key)
            if not entry or 'path' not in entry:
                return socket.respond(HTTPStatus.NOT_FOUND, 'No such recording')
            file = entry['path']
            if entry['kind'] == 'switch':
                result = entry['fixed']
                first = result['first_map']
                if not (room.isdecimal() and len(room)<=10 and first<=int(room)<first+result['maps']):
                    return socket.respond(HTTPStatus.NOT_FOUND, 'No such map')
                file = file.with_name(f'{file.name}_{int(room)}.json.gz')
            if not file.is_file():
                return socket.respond(HTTPStatus.NOT_FOUND, 'No such recording')
            headers['Content-Encoding'] = 'gzip'
            body = file.read_bytes()
        headers['Content-Length'] = str(len(body))
        return Response(200, 'OK', headers, body)
    if path not in FILES:
        return socket.respond(HTTPStatus.NOT_FOUND, 'Not found')
    file = FILES[path]
    body = file.read_bytes()
    headers = Headers({'Content-Type': TYPES[file.suffix] + '; charset=utf-8',
                       'Cache-Control': 'no-store', 'Content-Length': str(len(body))})
    return Response(200, 'OK', headers, body)


def random_lineup():
    return (1+secrets.randbelow(2),1+secrets.randbelow(2))


class Match:
    def __init__(self,random_start=False):
        self.mixed = self.auto_roster = random_start
        self.arena = (Arena(1+secrets.randbelow(999),extended=True,map_kind='rooms',teams=random_lineup())
                      if random_start else Arena(extended=True))
        self.mode = 'watch'
        self.running = False
        self.fast = False
        self.slots = [0, 2]
        self.policy = None
        self.stage = ''
        self.clear_inputs()
        self.reset_trace()

    def clear_inputs(self):
        self.inputs = [[0, 0, False, False, 0] for _ in range(2)]
        self.mouse = 0.
        self.pitch = 0.

    def reset_trace(self):
        self.frames = [self.frame()]
        self.saved = None
        self.saved_tick = -1

    def frame(self):
        return dict(self.arena.state(), stage=self.stage, mode=self.mode,
                    slots=self.slots.copy(), pitch=self.pitch,random_teams=self.mixed)

    def save(self):
        if self.arena.tick > self.saved_tick and self.arena.tick:
            self.saved = save_game(self.frames)
            self.saved_tick = self.arena.tick

    def command(self, msg):
        a = self.arena
        op = msg.get('op')
        map_kind = a.map_kind
        mixed = self.mixed
        if op == 'mode' and msg.get('value') in ('watch','hide','seek','dual'):
            self.mode = msg['value']
            # Keep the classroom duel for humans. A takeover mid-game keeps the original roster.
            if self.auto_roster and not a.tick and not self.running:
                mixed = self.mode=='watch' and map_kind=='rooms'
                if mixed!=self.mixed:
                    op='reset'
        if op == 'map':
            map_kind = msg.get('value')
            mixed = map_kind=='mixed'
            if mixed:
                map_kind='rooms'
            if map_kind not in ('quadrant', 'rooms'):
                return
            self.auto_roster=False
        if op == 'policy':
            key = msg['value']
            if key:
                entry = catalog().get(key)
                if not entry or not entry.get('weights'):
                    return
                self.policy = Policy(entry['weights'])
                a.god = entry['variant'] == 'god'
                if msg.get('matchMap') or entry.get('map_kind') == 'rooms':
                    map_kind = entry.get('map_kind','quadrant')
                    if msg.get('matchMap') or self.auto_roster:
                        mixed = map_kind=='rooms' and self.mode=='watch'
            else:
                self.policy = None
            self.stage = key
        if op in ('policy','map'):
            op = 'reset'
        if op == 'save':
            self.save()
        if op in ('reset', 'shuffle') or (op == 'play' and a.tick == END):
            shuffle = op=='shuffle' or (op=='play' and mixed)
            seed = (a.seed + secrets.randbelow(998)) % 999 + 1 if shuffle else a.seed
            if map_kind!=a.map_kind and map_kind=='quadrant':
                seed=1
            teams = (random_lineup() if shuffle or not self.mixed else a.teams) if mixed else (1,1)
            quadrant = bool(self.policy and self.policy.recurrent)
            if a.quadrant != quadrant or map_kind != a.map_kind or teams!=a.teams:
                old = a
                self.arena = a = Arena(seed,quadrant=quadrant,extended=True,map_kind=map_kind,teams=teams)
                a.god = old.god
                a.update()
                old.env.close()
            else:
                a.reset(seed)
            self.mixed=mixed
            self.slots=[0,2]
            self.running = self.fast = False
            self.clear_inputs()
            if self.policy:
                self.policy.reset(a.seed)
            self.reset_trace()
        if op == 'play':
            self.running = True
        if op == 'pause':
            self.running = self.fast = False
        if op == 'skip' and a.tick < a.prep:
            self.fast = self.running = True
        if op == 'vision':
            a.god = bool(msg['value'])
            a.last[:2] = [None, None]
            a.update()
        if op == 'switch':
            team=msg.get('team')
            if team in (0,1) and a.teams[team]==2:
                self.slots[team]^=1
        if op in ('reset', 'shuffle', 'pause', 'mode', 'switch'):
            self.clear_inputs()
        if op == 'keys':
            for i, row in enumerate(msg['value'][:2]):
                x, y, hold, toggle, turn = row
                self.inputs[i] = [float(x), float(y), bool(hold),
                                  self.inputs[i][3] or bool(toggle), float(turn)]
        if op == 'turn' and self.running:
            self.mouse = min(70., max(-70., self.mouse + float(msg['value'])))
            self.pitch = max(-.85, min(.7, float(msg.get('pitch', 0))))

    def advance(self):
        a = self.arena
        players = {}
        if self.mode in ('hide', 'dual'):
            players[self.slots[0]] = self.inputs[0]
        if self.mode in ('seek', 'dual'):
            players[self.slots[1]] = self.inputs[int(self.mode == 'dual')]
        if a.tick == 0:
            self.frames[0] = self.frame()
        first = self.slots[1] if self.mode == 'seek' else self.slots[0]
        if first in players:
            row = players[first].copy()
            # Preserve sub-bin mouse motion. A saturated swipe belongs to
            # this tick only, or the avatar keeps spinning after release.
            rotation = max(-5., min(5., self.mouse))
            self.mouse = 0.
            row[4] += rotation
            players[first] = row
        policy = self.policy.act(a) if self.policy and len(players)<len(a.players) else None
        a.drive(players, policy)
        self.frames.append(self.frame())
        for row in self.inputs:
            row[3] = False
        if a.tick >= a.prep:
            self.fast = False
        if a.tick == END:
            self.running = False
            self.save()

    def packet(self, advanced=False):
        # One ray-cast pass per simulated tick, shared with the trace.
        frame = self.frames[-1] if advanced else self.frame()
        return dumps(dict(frame, running=self.running, fast=self.fast, saved=self.saved))


async def game(ws):
    match = Match(random_start=True)
    dirty = asyncio.Event()
    dirty.set()

    async def receive():
        async for data in ws:
            match.command(json.loads(data))
            dirty.set()

    task = asyncio.create_task(receive())
    task.add_done_callback(lambda _: dirty.set())
    deadline = time.perf_counter()
    try:
        while not task.done():
            if not match.running:
                await dirty.wait()
                if task.done():
                    break
                deadline = time.perf_counter()
            dirty.clear()
            advanced = match.running
            if advanced:
                for _ in range(10 if match.fast else 1):
                    match.advance()
                    if not match.fast:
                        break
            await ws.send(match.packet(advanced))
            if match.running:
                deadline = max(deadline + 1/HZ, time.perf_counter())
                # On Windows/Python 3.12 the event-loop timer rounds by ~16 ms.
                # Sleep on a worker using the high-resolution OS timer, leaving
                # the WebSocket loop free to process input. No busy waiting.
                await asyncio.to_thread(wait_until, deadline)
    except ConnectionClosed:
        pass
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        match.arena.env.close()


def wait_until(deadline):
    remaining = deadline - time.perf_counter()
    if remaining > 0:
        time.sleep(remaining)


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--no-browser', action='store_true')
    parser.add_argument('--showcase', action='store_true', help='Open the offline replay viewer')
    options = parser.parse_args()
    for path in FILES.values():
        if not path.is_file():
            raise SystemExit(f'Missing file: {path}. See README.md')
    # A second launch should not fail when another local match is open.
    with socket.socket() as test:
        try:
            test.bind(('127.0.0.1', options.port))
        except OSError:
            test.bind(('127.0.0.1', 0))
        options.port = test.getsockname()[1]
    url = f'http://127.0.0.1:{options.port}'
    async with serve(game, '127.0.0.1', options.port, process_request=http,
                     origins=[url, f'http://localhost:{options.port}'],
                     compression=None, max_size=2048):
        print('Hide & Seek   ' + url + '    Ctrl+C to quit', flush=True)
        if not options.no_browser:
            if options.showcase:
                page = ROOT.parent / 'demo' / 'replay.html'
                webbrowser.open(page.as_uri() + f'?port={options.port}')
            else:
                webbrowser.open(url)
        await asyncio.Future()


if __name__ == '__main__':
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
