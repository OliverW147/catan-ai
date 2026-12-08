# Catan AI

A Catan (base game) engine and self-taught AI. The engine, search and inference are C++; training
is PyTorch. It comes with a page for playing against the bots and a table assistant that suggests
moves in a game you enter by hand.

## Quick start

Built and tested on Windows with MinGW-w64 g++ (C++17, AVX2) and Python 3.

```
./build.sh                # bin/catan.exe, bin/catan_gui.exe and bin/catan_features.dll
bin/catan.exe test        # rules tests and 3000 random games with invariant checks
python gui/server.py      # opens http://127.0.0.1:8777 (play) and serves /assist (table assistant)
```

The server needs only the Python standard library. Training needs PyTorch and NumPy. The trained
nets the bots play with are in `nets/` (see [The nets](#the-nets) for how each was trained). The
repository's path must not contain spaces, because net paths are passed to the engine unquoted.

## Rules

**Standard rules** (2-4 players, and a 2v2 team mode with `--teams 1`). Tiles, numbers and harbour
types are shuffled; the nine harbours sit at the official frame positions. The 6/8-not-adjacent
constraint is off by default (`--no68 1` turns it on).

* Setup uses snake order. The second settlement gives its starting resources.
* You can play one dev card per turn, before or after rolling, but not one bought that same turn.
  VP cards count immediately, so you can win on the turn you buy one.
* When a 7 is rolled, anyone with more than 7 cards discards half, rounded down. The robber must
  move, and the thief steals from a player next to the robber's new hex who has cards.
* If the bank can't pay everyone owed a resource, nobody gets it, unless only one player is owed it.
* Trading with other players is only with the player whose turn it is, after the roll, with at
  least one card each way. In team mode, teammates may give gifts.
* Longest Road needs 5 or more segments. The holder keeps it on a tie. If the holder's road is
  broken and others tie for longest, nobody holds it.
* Largest Army needs 3 or more knights, and you must strictly exceed the holder to take it.
* You win with 10 VP, checked only on your own turn.

**The 1v1 variant** (`--variant1v1 1`; "Rules" on the game page; the rules row in the assistant's
board editor) is a fixed bundle for 2 players:

* first to 15 points;
* discard only when holding more than 9 cards;
* friendly robber: the robber can't go on a hex next to any player showing 2 points or fewer, the
  one moving it included (VP cards don't count; if that rules out every hex, the rule is waived);
* balanced dice (below);
* number tokens along the rulebook spiral (5, 2, 6, 3, 8, 10, 9, 12, 11, 4, 8, 10, 9, 4, 5, 6, 3, 11),
  from a random corner, either way round, skipping the desert.

**Each net is trained for one rule set.** The `v1v1-*` nets were trained on exactly this bundle with
2 players, and every other net on the standard rules. The engine also takes the parts one at a time
(`--vp`, `--discard`, `--friendly`, `--balanced`, `--spiral`) for experiments, but no shipped net
has seen any other combination, so the game page and assistant offer only the two rule sets (the
variant only with 2 players), and the command line refuses `--variant1v1` with more players.

**Balanced dice.** Rolls come from a 36-card deck of dice pairs, reshuffled when fewer than 13 cards
remain. A total's weight drops 34% for each time it came up in the last 5 rolls, and the weight of
7 is scaled by how far the roller is below their share of the 7s so far, and lowered for a player on
a 7 streak (raised for the others). The deck is part of the position (`State::dice`), so the future
rolls depend only on things the engine knows.

## How it plays

* **Goal.** Each AI player maximises its own predicted win probability, or in team games the sum
  over its team. It assumes every other player does the same for themselves (max-n), so it does not
  assume everyone is ganging up on it.
* **Information.** Each player sees only what a human at the table could see and counts cards
  perfectly. Other players' dev card types stay hidden: the network gets their dev card count plus
  the composition of cards it hasn't seen. Dev card draws are chance nodes weighted by that unseen
  pool.
* **Card tracking.** Each bot keeps a set of possible hands for every opponent, each with a
  probability (`engine/tracker.*`). Public events (rolls, builds, trades, discards, monopoly) apply
  to every possibility, and possibilities that go negative are dropped. A steal between two other
  players splits each possibility by which card might have been taken, weighted by the victim's
  counts. The bot plans with the most likely hands, never the true ones.
* **Search.** Expectimax over the AI's whole turn: builds, dev cards, bank and port trades, robber
  moves and trade offers. Dev card draws and robber steals are chance nodes. Positions at the end of
  a turn are scored by the value network. Each node gets a cheap first pass over every option; the
  best few options are then searched deeper. Before the roll, rolling and a knight (with its robber
  move) are valued the same way: the steal averaged over the victim's cards, then the roll over
  every total, with the rest of the turn searched after each.
* **Trading.** The AI only offers a trade if it predicts the trade raises its own (or its team's)
  win chance *and* that the partner should accept, meaning the partner's predicted win chance rises
  too. Candidate offers are the trades that complete a build, plus the 4 best of every 1-2-card
  offer to every partner, each screened with one network evaluation. Incoming offers are accepted
  only if they raise its own win chance. After a player's first 3 offers in a turn, the gain must
  exceed 2 percentage points: a player who keeps offering is selecting for the AI's estimation
  errors (without this margin, a bot making about 15 offers a turn won half its games against three
  of ours). In 1v1 this means almost no trades. Teammates' offers need only a gain for the team.
* **Value network.** Sparse input features (about 220-300 active out of 1732): board, buildings,
  roads, ports, legal spots, per-player production, hand, VP, dev cards, expansion room, road
  potential and the balanced-dice deck. A first layer of 256, 384 or 512 units, then 64, ending in a
  softmax over the seats: each player's probability of winning. Inference updates only the
  first-layer inputs that changed since the previous position (as NNUE does in Stockfish), a few
  microseconds per position.
* **Ensembles.** The bots play with the mean prediction of several nets. Specialist nets carry a
  game type tag (`@4` 4 players, `@3`, `@2`, `@4t` 2v2, `@2v` the 1v1 variant) and vote only in that
  game type; nets tagged `@2v` are the only ones consulted in variant games. In 1v1 the play pages
  also average each net's view from both seats (`sym2:`).

## The nets

Every net learned from self-play alone, starting from a hand-written heuristic bot or from another
net. `gui/server.py` builds the default player from them (`PLAY_ENSEMBLE` and `VARIANT_1V1`).

**The training loop** (`train/loop.py`), one generation at a time:

1. Self-play: 8,000 games (20,000 in the first generation) with the current net, 400 evaluations a
   move, 3% random moves, near-greedy setup placements.
2. Targets: TD(lambda) with lambda 0.95 (lambda 1, the final result, when the games were played by
   the heuristic bot). Half of each game's positions are kept. With `--consensus 1` every seat's
   target is built from the mean of all seats' views (see below).
3. Training: the last 5 generations' data, up to 6,000 steps of 2,048 positions (at most 4 passes),
   AdamW, learning rate 1e-3, weight decay 1e-5, soft-target cross-entropy over the seats.
4. A check against the heuristic bot and the previous net (`runs/<name>/progress.csv`).

A **soup** (`train/soup.py`) is the average of the weights of a run's last few nets; it played better
than any single one of them. A **fine-tune** is a short run of the same loop started from a finished
net. Early runs used a harbour frame shifted one coastal edge from the official one (a bug, since
fixed), so those nets were fine-tuned 40 minutes on the official frame; the `v1v1` nets were also
fine-tuned on spiral-number boards, then again after the balanced-dice and road-potential inputs
were added (a net made before new inputs loads with zero weights for them and plays as before).

| File | Votes in | First layer | How it was trained |
|---|---|---|---|
| `shared-a`, `shared-b`, `shared-c` | every game type | 512 | One run over all game types at once (3 players 35%, 4 players 35%, 1v1 15%, 2v2 15% of games), started from the 3-player net; generations 14, 16 and 18. Each fine-tuned 40 min on the official frame, soup of the last 4. |
| `p4-a` | 4 players | 256 | 4-player run from the heuristic bot, generation 12 (about 50 min). Fine-tuned 40 min on the official frame, soup of 4. |
| `p4-b` | 4 players | 512 | Independent 4-player run from the heuristic bot, generation 16 (2.6 h). Fine-tuned 40 min, soup of 4. |
| `p4-c` | 4 players | 384 | 4-player run from the heuristic bot on the official frame, 3 h (45 generations, 372,000 games), soup of the last 6. |
| `p3` | 3 players | 256 | 3-player run started from the 4-player run's generation 12 (the net `p4-a` was fine-tuned from), generation 11. Fine-tuned 40 min, soup of 4. |
| `p2` | 1v1 | 256 | 1v1 run from the heuristic bot, soup of its last 6 nets. Fine-tuned 40 min, soup of 4. |
| `p2v2` | 2v2 | 256 | 2v2 run from the heuristic bot, generation 12. Fine-tuned 40 min, soup of 4. |
| `v1v1-a` | 1v1 variant | 256 | From the 1v1 soup, about 3 h under the variant rules (the second half with seat-averaged targets); then about 75 min on spiral-number boards, 75 min with the balanced-dice inputs and 95 min with the road inputs. Soup of the last 6 after each step. |
| `v1v1-b` | 1v1 variant | 512 | Independent run from the heuristic bot, 3 h under the variant rules; then about 85 min on spiral-number boards, 75 min with the balanced-dice inputs and 90 min with the road inputs. |
| `v1v1-c` | 1v1 variant | 512 | Independent run from the heuristic bot, 2.8 h under the variant rules with seat-averaged targets; then about 75 min on spiral-number boards and 95 min with the road inputs. |

All of it ran on one 4-core desktop CPU (7 threads); a 3-hour run is about 300,000-600,000 games.

## What made it stronger (and what didn't)

Measured by one changed bot against copies of a reference net (seats rotated over identical boards,
400-1600 boards per test, 400 evaluations per move unless noted). Points are win-rate percentage
points; the fair share is 25% in 4 players, 33.3% in 3 players and 50% in 1v1 and 2v2.

| Change | 4 players | 3 players | Status |
|---|---|---|---|
| screening every 1-2-card offer (4 extra offer candidates) | +4.4 | +3.2 | on (2v2: +10) |
| prediction ensemble of three nets from the shared run | about +2.5 | about +1.5 | on |
| + one specialist net per game type | +4.5 | +5.4 | on |
| + a second specialist from the same training run | +5.4 | +3.4 | no gain over one |
| + a second specialist from an independent run | +5.9 | +4.9 | replaced by the wide one |
| + instead a wide 4-player specialist (`p4-b`, first layer 512, 2.6 h) | +7.6 | | on |
| + a 4-player net from scratch on the faster engine (`p4-c`) | +1.1 and +2.2 (two board sets) | | on |
| every ensemble member fine-tuned 40 min on the official harbour frame, new ensemble vs old | +1.6 | +3.5 | on (2v2: +4.1, 1v1: +0.4) |
| bots place their two back-to-back settlements as a pair (`--setup-pair 12`) | +0.9 | -0.3 | no gain (1v1: -0.6) |
| 1v1: bots search the rest of the draft (`--setup-search 8`) | | | 1v1 +3.4, 1v1 variant +7.4: on in the GUI |
| 1v1: the seats' views averaged (`sym:<spec>`) | -2.1 | -0.1 | 1v1 +2.2, 1v1 variant +2.3: on for 1v1 only |
| bots search 1 placement ahead in the draft (`--setup-search 6 --setup-depth 1`) | +1.4 | +0.7 | not worth the time |
| 1v1 variant: net trained 1.5 h more with seat-averaged targets (`--consensus 1`) | | | +2.3 |
| 1v1 variant: a second, wider net from an independent run as an ensemble member | | | alone +0.1; as a second member +2.2: on |
| 1v1 variant: a third independent net | | | +2.5 and +1.0 (two sets of 1600 boards): on |
| 1v1 variant: all three fine-tuned 1.5 h with the road-potential inputs | | | +2.5 and +1.9 (two sets of 1600 boards): on |
| 1v1 variant: before-the-roll knight averaged over the coming roll | | | about +1.7 (pooled over 2400 boards): on with balanced dice |
| 1v1 variant: 2-ply re-scoring of the top 4 moves (`--deep 4`) | | | +2.0 (1600 boards), analysis 5x slower: off |
| one net distilled from the 3-net ensemble (`train/distill.py`) | +2.2 | +0.7 | as strong as the ensemble, a third of the cost |
| weight soup of 8 consecutive nets (`train/soup.py`) | about +1.5 | about +2.3 | used for every net |
| 800 evaluations a move instead of 400 | +1.1 | +1.5 | not worth it |
| 5000 evaluations instead of 1500 | +0.5 | -2.8 | no gain |
| 5 expansions per node, 8 robber options | +0.8 | 0.0 | no gain |
| 5 offers per turn instead of 3 | -0.5 | -0.9 | no gain |
| robber and monopoly averaged over the 4 likeliest opponent hands (`--world-avg 4`) | -0.1 | | no gain |

Net training plateaus after about 8 generations of a run: later nets play about equally well. A
specialist only helps the ensemble when it comes from an independent training run
(`train/loop.py --seed-offset`).

**Balanced-dice inputs.** In variant games the net gets 34 inputs from the dice deck, each against
fair dice: how the odds of the next roll differ, how the odds of the roll after that differ (for the
next player), how the mix of totals left in the deck differs, and how far into the deck the game is.
All 34 are zero for a fresh deck and with ordinary dice. In bot-against-bot play, knowing the deck
turned out to be worth about nothing: nets seeing the deck against the same nets seeing a fresh deck
(`--dice-blind 1`) scored 0.498 (800 boards) and 0.504 +- 0.017 (1600 boards). The assistant always
assumes a fresh deck unless a request lists the game's rolls (`diceRolls`, `[seat, total]` pairs,
which the engine replays with its `dicerolls` command).

**Road potential.** Without it, the nets got no path facts beyond each player's current longest road
and the spots in reach, so they rarely took the one road that stops an opponent joining two road
pieces into Longest Road, and sometimes built roads into dead ends. `roadPotential`
(`engine/core.cpp`) estimates, for each player, the longest road after 1 and after 2 more roads
(joins across a gap count) and the number of roads that lengthen it, working from the longest trail
ending at each corner. Against trying every road it is exact for +1 road 97.5% of the time and for
+2 roads 85.7% (average error 0.17). These are 4 inputs per seat. In 500 variant self-play games the
fine-tuned nets took an available blocking road 21% of the time (14 of 68), against 6% (3 of 54)
before.

**Seat-averaged training targets.** A net judging the same position from two seats used to rate each
seat about 10 points better from its own seat than from the other's (1v1; 2-3 points with more
players). Self-play targets were built per seat from that seat's own estimates, and a player's
estimates of its own moves are chosen to be high, so each seat's optimism fed itself.
`selfplay --consensus 1` (pass it through `train/loop.py --rules`) bootstraps every seat from the mean
of all seats' views: the 1v1 variant net's gap fell to 0.2 points early in the game and 1.9 late (the
standard 1v1 net: 14.6 down to 0.5). That made the nets consistent but not stronger on its own;
averaging the seats at play time still helps, as a small ensemble.

## Playing against the bots

```
./build.sh gui            # rebuilds only bin/catan_gui.exe (safe while training uses bin/catan.exe)
python gui/server.py      # opens http://127.0.0.1:8777 in your browser
```

Pick the number of bots, the rules, your seat, which nets the bots use (the ensemble is first) and a
strength level (fast / normal / extra search). The board, your hand, trades with the bank or with a
bot, dev cards and the log are all on the page. "win chances" shows the network's estimate of
everyone's chances from your seat; during the placement draft it plays the rest of the draft out
first (every player takes its best remaining spot). "show bot hands" reveals the bots' cards, for
checking what they are doing.

## Table assistant (for games played elsewhere)

`http://127.0.0.1:8777/assist` (same server) is for a game played at a real table. The server also
listens on the local network and prints the address for phones and other computers (`--local` turns
that off; Windows may ask once to allow Python through the firewall). Each device keeps its own
position in its browser.

* **Board.** Use "terrain and numbers" and click each hex: press w/b/s/g/o/d for the terrain, then
  the number, and Enter moves to the next hex. Click any harbour to set its type (3:1 or 2:1 of a
  resource), shift it one edge along the coast, or press "move elsewhere" and click the coastal edge
  where it is. "Shift all harbours" rotates all nine together. "Random board" makes one up for
  trying it out.
* **Recording.** Click the board for each setup placement in turn order; starting cards are added.
  Then record each turn: the dice total (production is shared out automatically), builds, dev
  cards, trades, the robber and steals, discards, and the end of the turn. A build pays its cost.
  After a 7 or a knight, click the hex the robber moved to: it asks who was robbed and, if you were
  involved, which card. "record a steal" enters a steal that wasn't recorded with the robber.
* **Hidden cards.** Hands are kept as weighted possibilities, like the bots' own card tracker. A
  steal you didn't see splits each possibility by which card it could have been. Building, trading,
  discarding or handing over cards to a monopoly rules out the possibilities that don't fit. The
  table shows expected counts, and hovering a card count shows the possible hands. Advice and trade
  checks are averaged over the likeliest possibilities.
* **Fixing mistakes.** Every number and piece is editable at any time ("Players and hands", "Turn",
  piece tools that place or remove without charging cards). Ctrl+Z / Ctrl+Y undo and redo, and
  undoing a recorded build also gives its cards back. Under "Players" in the board editor you can
  add or remove a player or change the turn order without starting a new position.
* **Advice.** "Best moves" lists the options of whoever must act now, with their win chances: setup
  spots (with the road), knight or roll, robber placements with the victim, discards, builds, bank
  trades, offers worth making to each player, and ending the turn. The best is highlighted on the
  board, and "Do it" records it. "Someone offers you a trade" says whether to accept, and warns when
  a trade helps the other player much more than you. In 2-player games the setup spots are valued by
  searching the whole rest of the draft (the other player's replies are the ones that hurt you
  most); with 3 or 4 players the rest of the draft is completed greedily.

## Commands

```
./build.sh                                     # builds bin/catan.exe and bin/catan_features.dll
bin/catan.exe test                             # rules tests + 3000 random games with invariant checks
python train/loop.py --run runs/main --hours 8 # self-play training (resumable)
# one shared net for every game type (players, t = 2v2, relative weight), starting from an existing net:
python train/loop.py --run runs/all --modes "3:35,4:35,2:15,4t:15" --init-net runs/p3/nets/g011 --h1 512 --hours 2
# a 1v1 variant net, fine-tuned from a shipped one, with seat-averaged targets:
python train/loop.py --run runs/v1v1 --players 2 --rules "--variant1v1 1 --consensus 1" --init-net nets/v1v1-a --h1 256 --hours 1.5
python train/soup.py runs/soups/main-last6 runs/main/nets/g010 runs/main/nets/g011 ...   # average weights
bin/catan.exe arena --a nets/p4-a.net --b heuristic --games 500
bin/catan.exe arena --players 2 --variant1v1 1 --a nets/v1v1-a.net --b nets/v1v1-b.net --games 800
bin/catan.exe arena --a NET --b NET --a-deep 4 --a-setup-look 8   # extra search for side A only
bin/catan.exe show --a NET                     # print one game move by move
```

`--init-net` takes a net's path without the extension: training starts from its PyTorch weights
(`.pt`) and the first generation is played with its engine export (`.net`); `nets/` has both for
every net. `runs/<name>/progress.csv` records, after every generation, the new
net's win rate against the heuristic bot and against the previous net.

`bin/catan.exe bench --a NET --games 30 --players 2` times single-threaded games and
`bin/catan.exe evalbench --a NET` times feature extraction and the net. The exe and
`bin/catan_features.dll` must be built from the same source, because both hold the harbour layout.

## Benchmarks against other bots

The harness for these games isn't part of this repository. Results on 2026-12-06 with a single
shared net, normal search, 200 games each, inside [Catanatron](https://github.com/bcollazo/catanatron)
(over 648 decisions, the legal-move lists agreed exactly between the two engines):

| Opponents | Our win rate | Fair share |
|---|---|---|
| 3x Catanatron AlphaBeta (4 players) | 63.0% +- 6.7 | 25% |
| 2x AlphaBeta (3 players) | 78.5% +- 5.7 | 33% |
| 1x AlphaBeta (1v1) | 80.5% +- 5.5 | 50% |
| 3x ValueFunction (4 players) | 70.5% +- 6.3 | 25% |

1v1 in the [catan-bots](https://github.com/vaibhavsiingh/catan-bots) harness, the same 300 games both
times, so the change is paired game by game:

| Opponent | single shared net | ensemble, seats averaged, draft search | Paired change |
|---|---|---|---|
| `ens_distill` (reports about 84% against AlphaBeta) | 54.7% | 62.7% | +8.0 +- 3.5 |
| `distill` | 59.0% | 64.0% | +5.0 +- 3.4 |

Against [TSVRN9/settlers_of_catan_rl](https://github.com/TSVRN9/settlers_of_catan_rl)'s v89w, inside
its own Rust engine (v89w's search reads the full state, including our hidden dev cards):

| Lineup | v89w trade setting | Our win rate | Fair share |
|---|---|---|---|
| ours (single shared net) + 3x v89w | its website's (at most 2 refused offers a turn) | 32.0% +- 6.5 | 25% |
| ours (ensemble) + 3x v89w | website | 46.0% +- 4.9 (400 games) | 25% |
| ours (ensemble fine-tuned on the official harbours) + 3x v89w | website | 48.5% +- 4.9 (400 games) | 25% |
| v89w + 3x ours (single shared net) | website | 78.0% +- 5.7 (v89w 22%) | 75% |
| ours (single shared net) + 3x v89w | uncapped haggling | 15.5% +- 5.0 | 25% |

The haggling row shows how trade acceptance can be exploited: a bot that keeps offering (about 1,260
offers a game) finds the trades a noisy estimate wrongly accepts. The acceptance margin after a
player's first 3 offers in a turn came from this (one haggling v89w against three of ours: 49.5% down
to 28.5%).

## Layout

* `engine/core.*`: board topology, game state, rules, longest road and road potential.
* `engine/features.*`: network inputs (perspective-correct).
* `engine/eval.*`: value net inference, ensembles, the heuristic evaluator and the cache.
* `engine/search.*`: turn planner (expectimax plus trades) and 2-ply re-scoring.
* `engine/agent.*`: agents and the game loop.
* `engine/tracker.*`: the hidden-card tracker.
* `engine/serve.cpp`, `engine/botserve.cpp`: the engine behind the play page and the assistant.
* `engine/main.cpp`: command-line front end (test, selfplay, arena, show, bench).
* `engine/capi.cpp`: feature extraction DLL for the trainer.
* `train/catan_train.py`: network, data loading, training and weight export.
* `train/loop.py`: generational self-play loop with TD(lambda) targets.
* `train/loop2.py`, `train/soup.py`, `train/distill.py`: incumbent loop with rollout labels, weight
  soups, distillation.
* `gui/server.py`, `gui/index.html`, `gui/assist.html`: the local web server, play page and table
  assistant.
* `nets/`: the trained nets the bots play with.
