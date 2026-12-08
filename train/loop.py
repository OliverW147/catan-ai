"""Self-play training loop.

generation 0 : games between heuristic bots (outcome targets) -> first net
generation k : games between copies of the latest net (TD(lambda) targets)
               -> train on a sliding window of recent games -> new net
After every generation the new net plays the fixed heuristic bot (1 net vs
3 heuristic seats, seats rotated over identical boards) and the previous net,
and the results go to <run>/progress.csv so strength can be watched live.

Usage: python train/loop.py --run runs/main --hours 1
"""
import argparse
import csv
import glob
import json
import os
import re
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import catan_train as ct  # noqa: E402

ROOT = ct.ROOT
EXE = os.path.join(ROOT, "bin", "catan.exe")
RULES = []  # extra engine options for every self-play and arena run (a rule variant)


BELOW_NORMAL = 0x00004000  # Windows priority class: keeps the desktop responsive


def lower_priority():
    if os.name == "nt":
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        k32.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k32.SetPriorityClass(k32.GetCurrentProcess(), BELOW_NORMAL)


def run_exe(args, log):
    cmd = [EXE] + [str(a) for a in args] + RULES
    t0 = time.time()
    flags = BELOW_NORMAL if os.name == "nt" else 0
    out = subprocess.run(cmd, capture_output=True, text=True, creationflags=flags)
    log(f"$ {' '.join(os.path.relpath(c, ROOT) if os.path.isabs(c) else c for c in cmd)}  ({time.time() - t0:.0f}s)")
    if out.returncode != 0:
        log(out.stdout + out.stderr)
        raise RuntimeError("engine command failed")
    return out.stdout


def arena(a, b, games, threads, players, budget, log, teams=0):
    out = run_exe(["arena", "--a", a, "--b", b, "--games", games, "--threads", threads, "--players", players,
                   "--budget", budget, "--teams", teams], log)
    for line in out.splitlines():
        if line.startswith("  A win rate"):
            log(line.strip())
    m = re.search(r"RESULT ([\d.]+) ([\d.]+) (\d+)", out)
    return float(m.group(1)), float(m.group(2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=os.path.join(ROOT, "runs", "main"))
    ap.add_argument("--hours", type=float, default=1.0)
    ap.add_argument("--players", type=int, default=4)
    ap.add_argument("--teams", type=int, default=0, help="1 = 2v2 team games (players must be 4)")
    ap.add_argument("--modes", default=None,
                    help='mix of game types for one shared net, e.g. "3:35,4:35,2:15,4t:15" '
                         '(players, t = 2v2 teams, relative weight); overrides --players/--teams')
    ap.add_argument("--threads", type=int, default=7, help="CPU threads (leave one free for the desktop)")
    ap.add_argument("--gen0-games", type=int, default=20000)
    ap.add_argument("--games", type=int, default=8000, help="self-play games per generation")
    ap.add_argument("--budget", type=int, default=400, help="search evaluations per decision")
    ap.add_argument("--lambda_", type=float, default=0.95, dest="lam")
    ap.add_argument("--keep", type=float, default=0.5)
    ap.add_argument("--window", type=int, default=5, help="generations of data to train on")
    ap.add_argument("--steps", type=int, default=6000, help="maximum training steps per generation")
    ap.add_argument("--max-epochs", type=float, default=4.0,
                    help="cap steps so each generation sees its training window at most this many times")
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--arena-boards", type=int, default=200)
    ap.add_argument("--h1", type=int, default=256)
    ap.add_argument("--h2", type=int, default=64)
    ap.add_argument("--seed-offset", type=int, default=0,
                    help="shifts every self-play and training seed, for an independent run of the same recipe "
                         "(independent nets make better ensemble members)")
    ap.add_argument("--roll-p", type=float, default=0.0, help="chance per turn of labelling the alternatives")
    ap.add_argument("--roll-setup-p", type=float, default=0.0, help="chance per setup placement of labelling them")
    ap.add_argument("--roll-k", type=int, default=6, help="alternatives labelled per sampled decision")
    ap.add_argument("--roll-m", type=int, default=1, help="playouts per alternative")
    ap.add_argument("--roll-budget", type=int, default=200, help="search budget of the playout players")
    ap.add_argument("--roll-weight", type=float, default=3.0, help="loss weight of rollout-labelled samples")
    ap.add_argument("--ema", type=float, default=0.0, help="EMA decay of the exported weights (0 = off)")
    ap.add_argument("--wd", type=float, default=1e-5, help="weight decay")
    ap.add_argument("--rules", default="",
                    help='engine options for a rule variant, e.g. "--variant1v1 1" (2 players: 15 points, discard '
                         'above 9, friendly robber, balanced dice, spiral numbers)')
    ap.add_argument("--exe", default=None, help="engine binary (default bin/catan.exe)")
    ap.add_argument("--init-net", default=None,
                    help="start from an existing net (path without extension) instead of heuristic games, "
                         "e.g. to adapt a 4-player net to 3 players")
    args = ap.parse_args()
    global EXE, RULES
    if args.exe:
        EXE = os.path.abspath(args.exe)
    RULES = args.rules.split()
    lower_priority()
    import torch
    torch.set_num_threads(min(4, args.threads))

    run = os.path.abspath(args.run)
    os.makedirs(os.path.join(run, "data"), exist_ok=True)
    os.makedirs(os.path.join(run, "nets"), exist_ok=True)
    state_path = os.path.join(run, "state.json")
    state = json.load(open(state_path)) if os.path.exists(state_path) else {"gen": 0, "games": 0, "elapsed": 0.0}
    logf = open(os.path.join(run, "log.txt"), "a")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    # game types this run trains and measures: (players, teams, weight, label)
    if args.modes:
        modes = []
        for tok in args.modes.split(","):
            kind, _, w = tok.partition(":")
            teams = "t" in kind
            players = 4 if teams else int(kind)
            modes.append((players, teams, float(w or 1), f"{players}p" + ("-2v2" if teams else "")))
    else:
        modes = [(args.players, bool(args.teams), 1.0, f"{args.players}p" + ("-2v2" if args.teams else ""))]
    prog_path = os.path.join(run, "progress.csv")
    new_prog = not os.path.exists(prog_path)
    prog = open(prog_path, "a", newline="")
    pw = csv.writer(prog)
    if new_prog:
        cols = ["gen", "elapsed_min", "selfplay_games", "val_loss", "val_acc"]
        for m in modes:
            cols += [f"{m[3]}_vs_heuristic", f"{m[3]}_vs_previous"]
        pw.writerow(cols)
        prog.flush()

    t_start = time.time()
    elapsed0 = state["elapsed"]
    deadline = t_start + args.hours * 3600
    fair = 0.5 if args.teams else 1.0 / args.players
    log(f"run {run}: starting at generation {state['gen']}, {args.hours}h budget, fair share {fair:.3f}")

    def net_path(g):
        return os.path.join(run, "nets", f"g{g:03d}")

    while time.time() < deadline:
        g = state["gen"]
        data_file = os.path.join(run, "data", f"g{g:03d}.bin")
        # 1. self-play
        if not os.path.exists(data_file):
            if g == 0 and args.init_net:
                spec, games, lam = os.path.abspath(args.init_net) + ".net", args.gen0_games, args.lam
            elif g == 0:
                spec, games, lam = "heuristic", args.gen0_games, 1.0
            else:
                spec, games, lam = net_path(g) + ".net", args.games, args.lam
            log(f"gen {g}: self-play {games} games with {os.path.basename(spec)} (lambda {lam})")
            out = run_exe(["selfplay", "--a", spec, "--games", games, "--threads", args.threads, "--players",
                           args.players, "--budget", args.budget, "--eps", 0.03, "--setup-temp", 0.01, "--keep",
                           args.keep, "--lambda", lam, "--seed", 1000 + g + args.seed_offset, "--teams", args.teams,
                           "--modes", args.modes or "", "--roll-p", args.roll_p if spec != "heuristic" else 0,
                           "--roll-setup-p", args.roll_setup_p if spec != "heuristic" else 0,
                           "--roll-k", args.roll_k, "--roll-m", args.roll_m, "--roll-budget", args.roll_budget,
                           "--out", data_file + ".tmp"], log)
            os.replace(data_file + ".tmp", data_file)
            log(out.strip().splitlines()[-1])
            state["games"] += games
        # 2. train the next net on the recent window
        files = sorted(glob.glob(os.path.join(run, "data", "g*.bin")))[-args.window:]
        feats = ct.Features()
        data = ct.load_samples(files, feats.sample_size)
        newest = ct.load_samples([files[-1]], feats.sample_size)
        nval = max(1000, len(newest) // 30)
        val = newest[-nval:]
        train = data[: len(data) - nval]
        log(f"gen {g}: training on {len(train)} positions from {len(files)} files")
        if g > 0:
            init = net_path(g) + ".pt"
        else:
            init = os.path.abspath(args.init_net) + ".pt" if args.init_net else None
        steps = int(min(args.steps, max(1000, len(train) * args.max_epochs / args.batch)))
        log(f"gen {g}: {steps} training steps")
        model = ct.train(train, val, steps, args.batch, args.lr, init, args.h1, args.h2, seed=g + args.seed_offset,
                         weight_decay=args.wd, roll_weight=args.roll_weight, ema_decay=args.ema)
        nxt = net_path(g + 1)
        import torch
        torch.save(model.state_dict(), nxt + ".pt")
        ct.export_net(model, nxt + ".net")
        vl, va = model.final_val
        del data, train
        # 3. measure strength in every game type: new net in one seat (or one team) vs the heuristic bot,
        #    and vs the previous net
        prev = net_path(g) + ".net" if g > 0 else (os.path.abspath(args.init_net) + ".net" if args.init_net else None)
        boards = max(60, args.arena_boards // len(modes))
        row_modes, summary = [], []
        for players, teams, _, label in modes:
            fair_m = 0.5 if teams else 1.0 / players
            wr, ci = arena(nxt + ".net", "heuristic", boards, args.threads, players, args.budget, log, int(teams))
            wp = float("nan")
            if prev:
                wp, _ = arena(nxt + ".net", prev, max(40, boards // 2), args.threads, players, args.budget, log,
                              int(teams))
            row_modes += [round(wr, 4), round(wp, 4)]
            summary.append(f"{label}: {wr:.3f} vs heuristic, {wp:.3f} vs previous (fair {fair_m:.3f})")
        state["gen"] = g + 1
        state["elapsed"] = elapsed0 + (time.time() - t_start)
        json.dump(state, open(state_path, "w"))
        pw.writerow([g + 1, round(state["elapsed"] / 60, 1), state["games"], round(vl, 4), round(va, 4)] + row_modes)
        prog.flush()
        log(f"== gen {g + 1}: " + " | ".join(summary) + f" | val loss {vl:.4f}, {state['games']} self-play games, "
            f"{state['elapsed'] / 60:.1f} min")
        # 4. keep disk use bounded
        old = sorted(glob.glob(os.path.join(run, "data", "g*.bin")))[:-args.window]
        for f in old:
            os.remove(f)
    log("time budget reached")


if __name__ == "__main__":
    main()
