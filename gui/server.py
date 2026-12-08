"""Local web GUI for playing against the bots, plus a table assistant for real games.

    python gui/server.py            (then open http://127.0.0.1:8777 if it doesn't open by itself)
    http://127.0.0.1:8777/assist    enter a real game's position and get the best moves
Other devices on the same network can use it too (the address is printed at start);
--local keeps it to this computer only; --port N serves on another port.

The game itself runs inside bin/catan_gui.exe ("serve" mode); this script only
relays browser requests to it. Standard library only.
"""
import glob
import http.server
import json
import os
import queue
import random
import re
import subprocess
import sys
import threading
import time
import webbrowser

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENGINE = os.path.join(ROOT, "bin", "catan_gui.exe")
GUI_DIR = os.path.join(ROOT, "gui")
PORT = 8777

# thinking settings per strength level: (evaluations per decision, deep re-score top K, setup lookahead K)
# (the 2-ply re-scoring and setup lookahead tested no stronger than plain search, so they are off)
LEVELS = {"fast": (200, 0, 0), "normal": (400, 0, 0), "extra": (1000, 0, 0)}


class Engine:
    def __init__(self, mode="serve"):
        self.mode = mode
        self.lock = threading.Lock()
        self.proc = None
        self._start()

    def _start(self):
        # run a private copy so bin/catan_gui.exe can be rebuilt while a game is open
        import shutil
        import tempfile
        import uuid
        self.started_mtime = os.path.getmtime(ENGINE)
        self.exe = os.path.join(tempfile.gettempdir(), f"catan_gui_{self.mode}_{os.getpid()}_{uuid.uuid4().hex[:10]}.exe")
        shutil.copy2(ENGINE, self.exe)
        self.proc = subprocess.Popen([self.exe, self.mode], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                     bufsize=1, cwd=ROOT)
        self.config = None
        self.last_used = time.time()

    def _stop(self):
        """Quit the process and delete its private copy of the exe."""
        try:
            self.proc.stdin.write("quit\n")
            self.proc.stdin.flush()
        except (OSError, ValueError):
            pass
        try:
            self.proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
        try:
            os.remove(self.exe)
        except OSError:
            pass

    def close(self):
        with self.lock:
            self._stop()

    def refresh_if_rebuilt(self):
        """Pick up a rebuilt engine when a new game starts."""
        with self.lock:
            if os.path.getmtime(ENGINE) > self.started_mtime:
                self._stop()
                self._start()

    def raw(self, lines):
        """Send lines, return the reply to the last one (the others' replies are read and dropped)."""
        with self.lock:
            self.last_used = time.time()
            if self.proc.poll() is not None:
                self._start()
            out = ""
            for line in lines:
                self.proc.stdin.write(line + "\n")
                self.proc.stdin.flush()
                out = self.proc.stdout.readline()
        return out

    def cmd(self, line):
        out = self.raw([line])
        if not out:
            return {"error": "engine stopped unexpectedly"}
        return json.loads(out)


class Assistant(Engine):
    """A separate engine process for the table assistant (gui/assist.html): it changes the
    harbour layout, which must not disturb a game in progress."""

    def __init__(self):
        super().__init__("botserve")

    def ask(self, body, line):
        spec = body.get("net") or best_spec()
        if not spec_ok(spec):
            return {"error": "bot file not found (paths with spaces are not supported)"}
        if os.path.getmtime(ENGINE) > self.started_mtime:
            with self.lock:
                self._stop()
                self._start()
        lines = []
        if self.config != spec:
            lines.append(f"config {spec} 400")
        ports = body.get("ports")
        if ports:
            lines.append("ports " + " ".join(str(int(e)) for e in ports))
        rules = body.get("rules")
        if rules and len(rules) == 4:
            lines.append("rules " + " ".join(str(int(x)) for x in rules))
        # balanced-dice deck (1v1 variant): always sent, so one position's deck never carries over to
        # another; "fresh" = a full deck. "diceRolls" lists the game's rolls so far, which the engine replays
        dice, rolls = body.get("dice"), body.get("diceRolls")
        if isinstance(rolls, list):  # [[seat, total], ...] since the game began: the engine replays them
            lines.append(f"dicerolls {len(rolls)} " + " ".join(f"{int(r[0])} {int(r[1])}" for r in rolls))
        else:
            lines.append("dice " + (" ".join(str(int(x)) for x in dice) if isinstance(dice, list) and dice else "fresh"))
        lines.append(line)
        out = self.raw(lines)
        if not out:
            return {"error": "engine stopped unexpectedly"}
        self.config = spec
        try:
            return json.loads(out)
        except json.JSONDecodeError:
            return {"error": out.strip()}


# Every browser tab playing against the bots has its own game in its own engine process (about
# 35 MB each), found by the id the page sends in the X-Client-Id header. Games left alone for
# IDLE_SECONDS are closed; past MAX_GAMES the one unused for longest makes room.
MAX_GAMES = 24
IDLE_SECONDS = 3 * 3600
GAMES = {}
GAMES_LOCK = threading.Lock()
CLIENT_RE = re.compile(r"^[0-9a-f]{16,64}$")

# The table assistant keeps its whole position in the browser and sends it with every request,
# so any free assistant process can answer anyone; a few of them let several people ask at once.
ASSIST_POOL = queue.Queue()
ASSIST_PROCS = 3


def game_for(client):
    """The engine holding this client's game, started if it has none yet."""
    with GAMES_LOCK:
        eng = GAMES.get(client)
        if eng is None:
            if len(GAMES) >= MAX_GAMES:
                oldest = min(GAMES, key=lambda c: GAMES[c].last_used)
                threading.Thread(target=GAMES.pop(oldest).close, daemon=True).start()
            eng = GAMES[client] = Engine()
        eng.last_used = time.time()
        return eng


def reap_idle_games():
    while True:
        time.sleep(60)
        now = time.time()
        with GAMES_LOCK:
            idle = [c for c, e in GAMES.items() if now - e.last_used > IDLE_SECONDS]
            gone = [GAMES.pop(c) for c in idle]
        for e in gone:
            e.close()


def assist_ask(body, line):
    a = ASSIST_POOL.get()
    try:
        return a.ask(body, line)
    finally:
        ASSIST_POOL.put(a)


# The bots' default player: the mean prediction of three nets from a shared run trained on every
# game type, plus specialist nets that only vote in the game type they were trained for ("@4" =
# 4-player games, "@3", "@2", "@4t" = 2v2, "@2v" = the 1v1 variant rules). See README.md for how
# each was trained and what it measured.
NETS = os.path.join(ROOT, "nets")
PLAY_ENSEMBLE = [os.path.join(NETS, f"shared-{x}.net") for x in "abc"] + [
    os.path.join(NETS, "p4-a.net") + "@4", os.path.join(NETS, "p4-b.net") + "@4", os.path.join(NETS, "p4-c.net") + "@4",
    os.path.join(NETS, "p3.net") + "@3",
    os.path.join(NETS, "p2.net") + "@2",
    os.path.join(NETS, "p2v2.net") + "@4t"]
# Trained only for the 1v1 variant (15 points, discard above 9, friendly robber, balanced dice,
# spiral numbers, all together): they are consulted in those games and never otherwise.
VARIANT_1V1 = [os.path.join(NETS, f"v1v1-{x}.net") for x in "abc"]


def best_net():
    """A single net to fall back on: the first shared net, else the newest net trained here."""
    g = os.path.join(NETS, "shared-a.net")
    if os.path.exists(g):
        return g
    nets = sorted(glob.glob(os.path.join(ROOT, "runs", "*", "nets", "*.net")), key=os.path.getmtime, reverse=True)
    return nets[0] if nets else "heuristic"


def best_spec():
    """What the bots play with by default: the ensemble if its nets are there, else the best single net."""
    if spec_ok("+".join(PLAY_ENSEMBLE)):
        variant = [p + "@2v" for p in VARIANT_1V1 if os.path.exists(p) and " " not in p]
        return "+".join(PLAY_ENSEMBLE + variant)
    return best_net()


def spec_ok(spec):
    if spec == "heuristic":
        return True
    return all(" " not in p and os.path.exists(p.split("@")[0]) for p in spec.split("+"))


def list_nets():
    nets = sorted(glob.glob(os.path.join(ROOT, "runs", "*", "nets", "*.net")), key=os.path.getmtime, reverse=True)
    out = []
    play = best_spec()
    if "+" in play:
        out.append({"spec": play, "label": "strongest: ensemble (3 shared nets + specialists for each game type)"})
    best = best_net()
    if best != "heuristic":
        name = os.path.relpath(best, ROOT)[:-4].replace(os.sep, " / ").replace("/ nets /", "/")
        out.append({"spec": best, "label": f"best single net: {name}"})
    for p in nets:
        run = os.path.basename(os.path.dirname(os.path.dirname(p)))
        age = (time.time() - os.path.getmtime(p)) / 60
        out.append({"spec": p, "label": f"{run} / {os.path.basename(p)[:-4]}  ({age:.0f} min old)"})
    out.append({"spec": "heuristic", "label": "hand-written heuristic (weak baseline)"})
    return out


class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def _send(self, code, body, ctype="application/json"):
        data = body.encode() if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        path = self.path.split("?")[0]
        if path in ("/", "/index.html"):
            with open(os.path.join(GUI_DIR, "index.html"), "rb") as f:
                self._send(200, f.read(), "text/html; charset=utf-8")
        elif path in ("/assist", "/assist.html"):
            with open(os.path.join(GUI_DIR, "assist.html"), "rb") as f:
                self._send(200, f.read(), "text/html; charset=utf-8")
        elif path == "/api/nets":
            self._send(200, json.dumps(list_nets()))
        else:
            self._send(404, "not found", "text/plain")

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0) or 0)
        if n > 16 * 1024 * 1024:
            return self._send(413, json.dumps({"error": "too large"}))
        raw = self.rfile.read(n)
        try:
            body = json.loads(raw or b"{}")
        except json.JSONDecodeError:
            body = {}
        path = self.path
        if path in ("/api/new", "/api/topo", "/api/state", "/api/advance", "/api/reveal", "/api/respond", "/api/act"):
            client = self.headers.get("X-Client-Id", "")
            if not CLIENT_RE.match(client):
                return self._send(400, json.dumps({"error": "this page is out of date: reload it"}))
            if path == "/api/topo" and client not in GAMES:
                return self._send(200, json.dumps({"state": {"started": False}}))
            engine = game_for(client)
        if path == "/api/new":
            players = int(body.get("players", 3))
            seat = body.get("seat", "random")
            seat = random.randrange(players) if seat == "random" else int(seat)
            seed = int(body.get("seed") or random.randrange(1, 2**31))
            spec = body.get("spec") or best_spec()
            if not spec_ok(spec):
                return self._send(200, json.dumps({"error": "bot file not found (paths with spaces are not supported)"}))
            budget, deep, look = LEVELS.get(body.get("level", "normal"), LEVELS["normal"])
            engine.refresh_if_rebuilt()
            rules = 1 if body.get("rules") == "variant1v1" else 0
            res = engine.cmd(f"new {players} {seat} {seed} {spec} {budget} {deep} {look} {rules}")
        elif path == "/api/topo":
            res = engine.cmd("topo")
        elif path == "/api/state":
            res = engine.cmd("state")
        elif path == "/api/advance":
            res = engine.cmd("advance")
        elif path == "/api/reveal":
            res = engine.cmd(f"reveal {1 if body.get('on') else 0}")
        elif path == "/api/respond":
            res = engine.cmd(f"respond {1 if body.get('accept') else 0}")
        elif path == "/api/act":
            give = [int(x) for x in body.get("give", [0] * 5)]
            get = [int(x) for x in body.get("get", [0] * 5)]
            fields = [int(body.get("type", 0)), int(body.get("a", 0)), int(body.get("b", 0)), int(body.get("c", 255))]
            res = engine.cmd("act " + " ".join(str(x) for x in fields + give + get))
        elif path == "/api/assist/topo":
            res = assist_ask(body, "topo")
        elif path == "/api/assist/analyze":
            res = assist_ask(body, f"analyze {int(body.get('budget', 1500))} {body.get('fields', '')}")
        elif path == "/api/assist/apply":
            act = " ".join(str(int(x)) for x in body.get("action", []))
            res = assist_ask(body, f"apply {act} {body.get('fields', '')}")
        elif path == "/api/assist/evaltrade":
            give = " ".join(str(int(x)) for x in body.get("give", [0] * 5))
            get = " ".join(str(int(x)) for x in body.get("get", [0] * 5))
            res = assist_ask(body, f"evaltrade {int(body.get('budget', 1500))} {int(body.get('who', 0))} {give} {get} "
                                   f"{body.get('fields', '')}")
        elif path == "/api/assist/evaloffer":
            give = " ".join(str(int(x)) for x in body.get("give", [0] * 5))
            get = " ".join(str(int(x)) for x in body.get("get", [0] * 5))
            res = assist_ask(body, f"evaloffer {int(body.get('budget', 1500))} {int(body.get('who', 0))} {give} {get} "
                                   f"{body.get('fields', '')}")
        else:
            return self._send(404, json.dumps({"error": "unknown endpoint"}))
        self._send(200, json.dumps(res))


def lan_address():
    """This computer's address on the local network (no packet is sent)."""
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        s.connect(("10.255.255.255", 1))
        return s.getsockname()[0]
    except OSError:
        return None
    finally:
        s.close()


def main():
    global PORT
    if "--port" in sys.argv:  # a second server (e.g. for testing) next to the one in use
        PORT = int(sys.argv[sys.argv.index("--port") + 1])
    if not os.path.exists(ENGINE):
        sys.exit(f"missing {ENGINE}: run ./build.sh gui first")
    for _ in range(ASSIST_PROCS):
        ASSIST_POOL.put(Assistant())
    threading.Thread(target=reap_idle_games, daemon=True).start()
    host = "127.0.0.1" if "--local" in sys.argv else "0.0.0.0"
    server = http.server.ThreadingHTTPServer((host, PORT), Handler)
    url = f"http://127.0.0.1:{PORT}/"
    print(f"serving {url}  (Ctrl+C to stop); table assistant at {url}assist", flush=True)
    lan = lan_address() if host == "0.0.0.0" else None
    if lan:
        print(f"on other devices on this network: http://{lan}:{PORT}/  and  http://{lan}:{PORT}/assist", flush=True)
    if "--no-browser" not in sys.argv:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        with GAMES_LOCK:
            engines = list(GAMES.values()) + list(ASSIST_POOL.queue)
            GAMES.clear()
        for e in engines:
            try:
                e.close()
            except Exception:
                pass


if __name__ == "__main__":
    main()
