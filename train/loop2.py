"""Incumbent training loop with weight soups (after TSVRN9/settlers_of_catan_rl's findings).

Each round:
  1. self-play with the incumbent net, with rollout-labelled alternatives (--roll-p)
  2. train several draws (different seeds) from the incumbent on the recent window
  3. greedy soup: start from the incumbent's weights; add draws best-first, each kept only if the
     averaged net scores better against the incumbent in a short screen
  4. gate: the soup plays the incumbent on fresh boards in every game type; it becomes the new
     incumbent only if its combined edge is above `--accept-z` standard errors
A single training pass tends to land a little below the net it started from (the play optimum and
the loss optimum differ); averaging draws with the incumbent and gating on play keeps rounds from
regressing and turns the good draws into progress.

Usage:
  python train/loop2.py --run runs/roll --init-net runs/all/nets/g014 --hours 6
"""
import argparse
import csv
import json
import math
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import catan_train as ct  # noqa: E402
from loop import ROOT, lower_priority, run_exe  # noqa: E402

KIND_OFFSET = 313  # byte offset of Sample.kind (after the 312-byte State and the winner byte)


def parse_modes(text):
    modes = []
    for tok in text.split(","):
        kind, _, w = tok.partition(":")
        teams = "t" in kind
        players = 4 if teams else int(kind)
        modes.append((players, teams, float(w or 1), f"{players}p" + ("-2v2" if teams else "")))
    return modes


def arena_raw(a, b, boards, threads, players, teams, budget, seed, log):
    out = run_exe(["arena", "--a", a, "--b", b, "--games", boards, "--threads", threads, "--players", players,
                   "--teams", int(teams), "--budget", budget, "--seed", seed], log)
    m = re.search(r"RESULT ([\d.]+) ([\d.]+) (\d+)", out)
    return float(m.group(1)), int(m.group(3))


def match(a, b, modes, boards, args, seed, log):
    """Combined edge of net a over net b: weighted mean over game types of (win rate - fair) / fair."""
    num = var = wsum = 0.0
    parts = []
    for players, teams, w, label in modes:
        fair = 0.5 if teams else 1.0 / players
        nb = max(20, int(boards * w / max(m[2] for m in modes)))
        wr, n = arena_raw(a, b, nb, args.threads, players, teams, args.budget, seed, log)
        se = math.sqrt(max(wr * (1 - wr), 1e-6) / n)
        num += w * (wr - fair) / fair
        var += (w * se / fair) ** 2
        wsum += w
        parts.append(f"{label} {wr:.3f}")
    return num / wsum, math.sqrt(var) / wsum, ", ".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--init-net", required=True, help="starting incumbent (path without extension)")
    ap.add_argument("--hours", type=float, default=6.0)
    ap.add_argument("--modes", default="3:35,4:35,2:15,4t:15")
    ap.add_argument("--threads", type=int, default=7)
    ap.add_argument("--games", type=int, default=4000)
    ap.add_argument("--budget", type=int, default=400)
    ap.add_argument("--lambda_", type=float, default=0.95, dest="lam")
    ap.add_argument("--keep", type=float, default=0.5)
    ap.add_argument("--roll-p", type=float, default=0.1)
    ap.add_argument("--roll-setup-p", type=float, default=0.25)
    ap.add_argument("--roll-k", type=int, default=6)
    ap.add_argument("--roll-m", type=int, default=1)
    ap.add_argument("--roll-budget", type=int, default=200)
    ap.add_argument("--selfplay-extra", default="", help="extra engine flags for self-play, e.g. '--wide-trades 4'")
    ap.add_argument("--selfplay-spec", default="",
                    help="who plays the self-play games and rollouts, as paths without extension joined by '+' "
                         "(an ensemble plays better than one net, so its games are better labels); default: the incumbent")
    ap.add_argument("--teachers", default="", help="comma-separated paths without extension: train draws towards "
                    "these nets' mean prediction (knowledge distillation)")
    ap.add_argument("--distill", type=float, default=0.5, help="weight of the teachers' prediction in the target")
    ap.add_argument("--window", type=int, default=3)
    ap.add_argument("--draws", type=int, default=4)
    ap.add_argument("--td-weights", default="0", help="loss weight of game-position samples, cycled over draws "
                    "(0 = rollout-labelled alternatives only, which trained better in TSVRN9's and our round 0)")
    ap.add_argument("--roll-weight", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--epochs", type=float, default=1.5)
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=2048)
    ap.add_argument("--screen-boards", type=int, default=150, help="boards for the biggest mode in a screen")
    ap.add_argument("--gate-boards", type=int, default=1000)
    ap.add_argument("--soup", default="uniform", choices=["uniform", "greedy"],
                    help="uniform: average the incumbent with every draw that is not clearly worse in its screen; "
                         "greedy: add draws one by one, each kept only if the screen improves (noisy at small screens)")
    ap.add_argument("--accept-z", type=float, default=1.0)
    args = ap.parse_args()
    lower_priority()
    import torch
    torch.set_num_threads(min(4, args.threads))

    run = os.path.abspath(args.run)
    for d in ("data", "nets"):
        os.makedirs(os.path.join(run, d), exist_ok=True)
    state_path = os.path.join(run, "state.json")
    if os.path.exists(state_path):
        state = json.load(open(state_path))
    else:
        state = {"round": 0, "incumbent": os.path.abspath(args.init_net), "games": 0, "elapsed": 0.0}
    logf = open(os.path.join(run, "log.txt"), "a")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    modes = parse_modes(args.modes)
    prog_path = os.path.join(run, "progress.csv")
    new_prog = not os.path.exists(prog_path)
    prog = open(prog_path, "a", newline="")
    pw = csv.writer(prog)
    if new_prog:
        pw.writerow(["round", "elapsed_min", "selfplay_games", "draw_scores", "soup_size", "gate_edge", "gate_se",
                     "gate_detail", "accepted", "incumbent"])
        prog.flush()
    td_weights = [float(x) for x in args.td_weights.split(",")]
    t_start = time.time()
    elapsed0 = state["elapsed"]
    deadline = t_start + args.hours * 3600
    log(f"run {run}: round {state['round']}, incumbent {os.path.relpath(state['incumbent'], ROOT)}")

    while time.time() < deadline:
        # a PAUSE file in the run folder holds the loop at the next round boundary (frees the CPU for tests)
        if os.path.exists(os.path.join(run, "PAUSE")):
            log("paused (remove PAUSE to continue)")
            while os.path.exists(os.path.join(run, "PAUSE")):
                time.sleep(10)
            log("resumed")
        r = state["round"]
        inc = state["incumbent"]
        data_file = os.path.join(run, "data", f"r{r:03d}.bin")
        # 1. self-play
        if not os.path.exists(data_file):
            if args.selfplay_spec:
                players = "+".join(os.path.abspath(p) + ".net" for p in args.selfplay_spec.split("+"))
            else:
                players = inc + ".net"
            log(f"round {r}: self-play {args.games} games with {os.path.relpath(players.split('+')[0], ROOT)}"
                + (f" and {players.count('+')} more nets" if "+" in players else ""))
            out = run_exe(["selfplay", "--a", players, "--games", args.games, "--threads", args.threads,
                           "--budget", args.budget, "--eps", 0.03, "--setup-temp", 0.01, "--keep", args.keep,
                           "--lambda", args.lam, "--seed", 7000 + r, "--modes", args.modes,
                           "--roll-p", args.roll_p, "--roll-setup-p", args.roll_setup_p, "--roll-k", args.roll_k,
                           "--roll-m", args.roll_m, "--roll-budget", args.roll_budget, "--out", data_file + ".tmp"]
                          + args.selfplay_extra.split(), log)
            os.replace(data_file + ".tmp", data_file)
            log(out.strip().splitlines()[-1])
            state["games"] += args.games
            json.dump(state, open(state_path, "w"))
        # 2. training draws
        files = sorted(f for f in os.listdir(os.path.join(run, "data")) if f.endswith(".bin"))[-args.window:]
        files = [os.path.join(run, "data", f) for f in files]
        feats = ct.Features()
        data = ct.load_samples(files, feats.sample_size)
        newest = ct.load_samples([files[-1]], feats.sample_size)
        val = newest[-max(1000, len(newest) // 30):]
        nval = len(val)
        sd_inc = ct.pad_inputs(torch.load(inc + ".pt", map_location="cpu"), ct.Features().nfeat)
        h1, h2 = sd_inc["emb.weight"].shape[1], sd_inc["l2.weight"].shape[0]
        draws = []
        for d in range(args.draws):
            tw = td_weights[d % len(td_weights)]
            tr = data[: len(data) - nval]  # the validation rows are the newest file's tail
            if tw == 0:
                tr = tr[tr[:, KIND_OFFSET] == 1]
            steps = int(min(args.steps, max(500, len(tr) * args.epochs / args.batch)))
            log(f"round {r}: draw {d} (td weight {tw}): {steps} steps on {len(tr)} samples from {len(files)} files")
            teachers = [os.path.abspath(t) + ".pt" for t in args.teachers.split(",") if t]
            model = ct.train(tr, val, steps, args.batch, args.lr, inc + ".pt", h1, h2, seed=r * 100 + d,
                             roll_weight=args.roll_weight / max(tw, 1e-9) if tw > 0 else 1.0,
                             ema_decay=args.ema, teachers=teachers, distill=args.distill)
            path = os.path.join(run, "nets", f"r{r:03d}_d{d}")
            torch.save(model.state_dict(), path + ".pt")
            ct.export_net(model, path + ".net")
            draws.append(path)
            del model
        del data
        # 3. greedy soup, seeded with the incumbent
        screen_seed = 900000 + r * 1000
        scored = []
        for p in draws:
            edge, se, detail = match(p + ".net", inc + ".net", modes, args.screen_boards, args, screen_seed, log)
            log(f"round {r}: screen {os.path.basename(p)}: edge {edge:+.3f} +- {se:.3f} ({detail})")
            scored.append((edge, se, p))
        scored.sort(reverse=True)
        members = [sd_inc]
        best = 0.0
        soup_path = os.path.join(run, "nets", f"r{r:03d}_soup")

        def write_soup(sds, path):
            avg = {k: sum(sd[k].float() for sd in sds) / len(sds) for k in sds[0]}
            model = ct.ValueNet(ct.Features().nfeat, h1, h2)
            model.load_state_dict(avg)
            torch.save(model.state_dict(), path + ".pt")
            ct.export_net(model, path + ".net")

        if args.soup == "uniform":
            kept = [p for edge, se, p in scored if edge >= -2 * se]
            members = members + [ct.pad_inputs(torch.load(p + ".pt", map_location="cpu"), ct.Features().nfeat) for p in kept]
            log(f"round {r}: uniform soup of the incumbent and {len(kept)} of {len(scored)} draws")
            scored_iter = []
        else:
            scored_iter = scored
        for edge, se, p in scored_iter:
            if edge < -2 * se:
                continue
            trial = members + [ct.pad_inputs(torch.load(p + ".pt", map_location="cpu"), ct.Features().nfeat)]
            write_soup(trial, soup_path + "_try")
            sedge, sse, detail = match(soup_path + "_try.net", inc + ".net", modes, args.screen_boards, args,
                                       screen_seed, log)
            keep = sedge > best
            log(f"round {r}: soup + {os.path.basename(p)} ({len(trial)} nets): edge {sedge:+.3f} +- {sse:.3f} "
                f"({detail}) -> {'kept' if keep else 'dropped'}")
            if keep:
                members, best = trial, sedge
        for ext in (".pt", ".net"):
            if os.path.exists(soup_path + "_try" + ext):
                os.remove(soup_path + "_try" + ext)
        # 4. gate on fresh boards
        accepted, gedge, gse, gdetail = False, float("nan"), float("nan"), ""
        if len(members) > 1:
            write_soup(members, soup_path)
            gedge, gse, gdetail = match(soup_path + ".net", inc + ".net", modes, args.gate_boards, args,
                                        5000000 + r * 7919, log)
            accepted = gedge > args.accept_z * gse
            log(f"round {r}: gate {len(members)}-net soup vs incumbent: edge {gedge:+.3f} +- {gse:.3f} ({gdetail}) "
                f"-> {'ACCEPTED' if accepted else 'rejected'}")
            if accepted:
                state["incumbent"] = soup_path
        else:
            log(f"round {r}: no draw improved the soup; incumbent kept")
        state["round"] = r + 1
        state["elapsed"] = elapsed0 + (time.time() - t_start)
        json.dump(state, open(state_path, "w"))
        pw.writerow([r, round(state["elapsed"] / 60, 1), state["games"],
                     " ".join(f"{e:+.3f}" for e, _, _ in scored), len(members),
                     round(gedge, 4), round(gse, 4), gdetail, int(accepted),
                     os.path.relpath(state["incumbent"], ROOT)])
        prog.flush()
        # keep disk use bounded: old data and rejected draws
        allf = sorted(f for f in os.listdir(os.path.join(run, "data")) if f.endswith(".bin"))
        for f in allf[:-args.window]:
            os.remove(os.path.join(run, "data", f))
    log("time budget reached")


if __name__ == "__main__":
    main()
