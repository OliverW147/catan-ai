// "botserve" mode: answers "what would our bot do here?" for positions sent by
// another program (used to play our bot inside other Catan engines).
//
// Commands (one per line, replies are one line each):
//   config <netSpec> <budget>          -> ok
//   topo                               -> JSON with our hex centres, corners and edges
//   ports <e0> ... <e8>                -> ok   (our edge ids of the 9 harbours)
//   rules <vp> <discardAbove> <friendly 0|1> <balanced 0|1>
//                                      -> ok   (rules of the positions that follow)
//   dice <left2..left12> <n> <last n rolls, oldest first> <7s by seat 0..3> <streakSeat|-1> <streak>
//        <thrownMask>                  -> ok   (balanced dice: the deck of the positions that follow;
//                                         "dice fresh" = a full deck, the default)
//   dicerolls <n> <seat total> x n     -> ok   (the same, from the game's rolls so far, oldest first)
//   decide <fields...> [proposed]      -> <type> <a> <b> <c> <give0..4> <get0..4>
//                                         (proposed = domestic offers already made this turn)
//   trades <0|1> <maxGive>             -> ok   (let our bot offer domestic trades, at most maxGive cards)
//   param <name> <value>               -> ok   (respond, accept-margin, accept-free, accept-rel,
//                                         trade-margin,
//                                         tradecands, wide-trades)
//   respond <fields...> <offerer> <give0..4> <get0..4>
//                                      -> 1 or 0: does the seat in the fields accept this offer?
//                                         (give/get are the offerer's sides)
//   rejected <fields...> <give0..4> <get0..4> <partner>
//                                      -> ok   (our offer was refused; not repeated this turn)
// decide fields, in order:
//   seat numPlayers cur phase robber setupStep lastSetupVert freeRoads
//   devPlayedThisTurn hasRolled turn longestRoad largestArmy
//   hexRes[19] hexNum[19] portType[9] vOwn[54] eOwn[72] bank[5] devPlayed[5]
//   per player: res[5] dev[5] devNew[5] knights discardNeed
// (-1 means "none" for lastSetupVert, longestRoad, largestArmy.)
#include <algorithm>
#include <atomic>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "agent.h"

namespace catanai {

// rules of the game being analysed: points to win, discard above, friendly robber, balanced dice
static int g_rules[4] = {10, 7, 0, 0};
// balanced-dice deck of the game being analysed (a fresh deck until the "dice" command says otherwise)
static DiceDeck g_dice;
static bool g_diceSet = false;

static bool readState(std::istringstream& in, State& s, int& seat) {
  memset(&s, 0, sizeof s);
  int np, cur, phase, robber, setupStep, lastSetupVert, freeRoads, devPlayed, hasRolled, turn, lr, la;
  if (!(in >> seat >> np >> cur >> phase >> robber >> setupStep >> lastSetupVert >> freeRoads >> devPlayed >>
        hasRolled >> turn >> lr >> la))
    return false;
  auto readArr = [&](uint8_t* a, int n) {
    for (int i = 0; i < n; ++i) {
      int x;
      if (!(in >> x)) return false;
      a[i] = (uint8_t)x;
    }
    return true;
  };
  if (!readArr(s.hexRes, NH) || !readArr(s.hexNum, NH) || !readArr(s.portType, NPORTS) || !readArr(s.vOwn, NV) ||
      !readArr(s.eOwn, NE) || !readArr(s.bank, 5) || !readArr(s.devPlayed, 5))
    return false;
  for (int p = 0; p < np; ++p) {
    Player& P = s.pl[p];
    int kn, need;
    if (!readArr(P.res, 5) || !readArr(P.dev, 5) || !readArr(P.devNew, 5) || !(in >> kn >> need)) return false;
    P.knights = (uint8_t)kn;
    s.discardNeed[p] = (uint8_t)need;
    if (need > 0) s.discardMask |= (uint8_t)(1 << p);
  }
  s.numPlayers = (uint8_t)np;
  s.cur = (uint8_t)cur;
  s.phase = (uint8_t)phase;
  s.robber = (uint8_t)robber;
  s.setupStep = (uint8_t)setupStep;
  s.lastSetupVert = lastSetupVert < 0 ? NONE : (uint8_t)lastSetupVert;
  s.freeRoads = (uint8_t)freeRoads;
  s.devPlayedThisTurn = (uint8_t)devPlayed;
  s.returnPhase = hasRolled ? PH_MAIN : PH_PREROLL;
  s.turn = (uint16_t)turn;
  s.longestRoad = lr < 0 ? NONE : (uint8_t)lr;
  s.largestArmy = la < 0 ? NONE : (uint8_t)la;
  s.winner = NONE;
  s.vpToWin = (uint8_t)g_rules[0];
  s.discardLimit = (uint8_t)g_rules[1];
  s.friendlyRobber = (uint8_t)g_rules[2];
  s.balancedDice = (uint8_t)g_rules[3];
  if (g_diceSet) s.dice = g_dice;
  else diceFresh(s.dice);
  for (int i = 0; i < MAXP; ++i) s.team[i] = (uint8_t)i;
  // derived fields
  const Topology& t = topo();
  for (int v = 0; v < NV; ++v) {
    int o = owner(s, v);
    if (o < 0) continue;
    if (isCity(s, v)) s.pl[o].cities++;
    else s.pl[o].settlements++;
    if (t.vertPort[v] >= 0) s.pl[o].portMask |= (uint8_t)(1 << s.portType[t.vertPort[v]]);
  }
  for (int e = 0; e < NE; ++e)
    if (s.eOwn[e]) s.pl[s.eOwn[e] - 1].roads++;
  for (int p = 0; p < np; ++p) {
    Player& P = s.pl[p];
    P.devCount = 0;
    for (int d = 0; d < 5; ++d) P.devCount = (uint8_t)(P.devCount + P.dev[d] + P.devNew[d]);
    P.roadLen = (uint8_t)computeRoadLen(s, p);
  }
  return true;
}

// ---------------------------------------------------------------- assistant support
// (gui/assist.html: a position entered by hand, analysed for the player to move)

// The inverse of readState: a position as decide fields.
static std::string writeFields(const State& s, int seat) {
  std::ostringstream o;
  bool rolled = s.phase == PH_MAIN || ((s.phase == PH_ROBBER || s.phase == PH_DISCARD || s.phase == PH_ROADBUILD) &&
                                       s.returnPhase == PH_MAIN);
  o << seat << " " << (int)s.numPlayers << " " << (int)s.cur << " " << (int)s.phase << " " << (int)s.robber << " "
    << (int)s.setupStep << " " << (s.lastSetupVert == NONE ? -1 : (int)s.lastSetupVert) << " " << (int)s.freeRoads
    << " " << (int)s.devPlayedThisTurn << " " << (rolled ? 1 : 0) << " " << s.turn << " "
    << (s.longestRoad == NONE ? -1 : (int)s.longestRoad) << " " << (s.largestArmy == NONE ? -1 : (int)s.largestArmy);
  auto arr = [&](const uint8_t* a, int n) {
    for (int i = 0; i < n; ++i) o << " " << (int)a[i];
  };
  arr(s.hexRes, NH);
  arr(s.hexNum, NH);
  arr(s.portType, NPORTS);
  arr(s.vOwn, NV);
  arr(s.eOwn, NE);
  arr(s.bank, 5);
  arr(s.devPlayed, 5);
  for (int p = 0; p < s.numPlayers; ++p) {
    const Player& P = s.pl[p];
    arr(P.res, 5);
    arr(P.dev, 5);
    arr(P.devNew, 5);
    o << " " << (int)P.knights << " " << (int)s.discardNeed[p];
  }
  return o.str();
}

static std::string actionJson(const Action& a, const Vec* v, int np) {
  std::ostringstream o;
  o << "{\"t\":" << (int)a.type << ",\"a\":" << (int)a.a << ",\"b\":" << (int)a.b << ",\"c\":" << (int)a.c
    << ",\"give\":[";
  for (int r = 0; r < 5; ++r) o << (r ? "," : "") << (int)a.give[r];
  o << "],\"get\":[";
  for (int r = 0; r < 5; ++r) o << (r ? "," : "") << (int)a.get[r];
  o << "]";
  if (v) {
    o << ",\"win\":[";
    for (int p = 0; p < np; ++p) o << (p ? "," : "") << (*v)[p];
    o << "]";
  }
  o << "}";
  return o.str();
}

// How far the assistant searches the placement draft: with two players, the whole draft (4
// placements): the one placing now weighs its 12 best spots (by the value right after placing),
// later placements their 10 best. With more players the whole draft is too big a tree, and the
// greedy completion (with the pair lookahead for back-to-back placements) is used instead: bots
// searching one or two placements ahead gained only about 1 point in 4p and none in 3p (800
// boards, twice), for seconds of extra time per analysis.
static bool draftSearched(const State& s) { return s.numPlayers == 2 && !s.teamMode; }
static constexpr int kDraftDepth = 8, kDraftRoot = 12, kDraftWidth = 10;

// The searched draft value of several positions from persp's seat, spread over threads: each
// thread has its own evaluator (a net evaluator keeps state between calls).
static std::vector<Vec> draftValues(const std::vector<State>& pos, int persp, Evaluator* ev,
                                    const std::vector<Evaluator*>& pool, const SearchParams& prm) {
  std::vector<Vec> out(pos.size());
  std::atomic<size_t> next{0};
  auto work = [&](Evaluator* e) {
    TurnPlanner pl(e, prm);
    for (size_t i; (i = next++) < pos.size();) out[i] = pl.draftValue(pos[i], persp, kDraftDepth, kDraftWidth);
  };
  std::vector<std::thread> th;
  for (size_t k = 0; k < pool.size() && k + 1 < pos.size(); ++k) th.emplace_back(work, pool[k]);
  work(ev);
  for (auto& t : th) t.join();
  return out;
}

// Ranked options for whoever decides in `s0`, with win chances for every player as that
// player sees them (other players' dev card types hidden), plus the position's current value.
// `seat` is the person asking: when someone else decides, that player's own dev card types are
// unknown to the asker too, so only their count is used.
static std::string analyzeJson(const State& s0, int seat, Evaluator* ev, const std::vector<Evaluator*>& pool,
                               SearchParams prm, Rng& rng) {
  const int np = s0.numPlayers;
  std::ostringstream o;
  if (s0.phase == PH_OVER) {
    Vec v{};
    terminalValue(s0, v.data());
    o << "{\"decider\":-1,\"win\":[";
    for (int p = 0; p < np; ++p) o << (p ? "," : "") << v[p];
    o << "],\"choices\":[]}";
    return o.str();
  }
  const int me = decider(s0);
  State v = makeView(s0, me);
  if (me != seat && !(v.teamMode && sameTeam(v, me, seat))) {
    memset(v.pl[me].dev, 0, 5);  // devCount keeps the number of cards
    memset(v.pl[me].devNew, 0, 5);
  }
  // Robber placements: the ones the bots consider (a rule ranks them, and it never favours
  // blocking your own hexes), then the net judges those. Letting the net score every hex let
  // it pick self-blocks, because "the robber is next to me" usually means "I'm the leader".
  prm.robberK = 10;
  prm.eps = 0.0f;
  // (2-ply re-scoring, deepTop 4, was tried here for the 1v1 variant: +2 points over 1600 boards with
  // trade offers kept out of the re-scoring, but each analysis about 5x slower; off for now)
  TurnPlanner planner(ev, prm);
  std::vector<TurnPlanner::Choice> ch;
  std::vector<Action> none;
  auto evalAt = [&](const State& c) { return planner.evalAs(c, me); };
  auto add = [&](const Action& a, const Vec& val) { ch.push_back({a, val}); };
  Vec now{};
  const Topology& t = topo();
  if (v.phase == PH_SETUP_SETTLE) {
    // each free spot with its best road
    for (int vx = 0; vx < NV; ++vx) {
      if (!settleSpotFree(v, vx)) continue;
      Action a;
      a.type = A_SETUP_SETTLE;
      a.a = (uint8_t)vx;
      State c1 = v;
      apply(c1, a, rng);
      bool any = false;
      Vec best{};
      float bestO = -1.0f;
      for (int j = 0; j < t.vertEdgeN[vx]; ++j) {
        int e = t.vertEdge[vx][j];
        if (c1.eOwn[e]) continue;
        State c2 = c1;
        Action r;
        r.type = A_SETUP_ROAD;
        r.a = (uint8_t)e;
        apply(c2, r, rng);
        Vec val = evalAt(c2);
        if (objective(v, me, val) > bestO) {
          bestO = objective(v, me, val);
          best = val;
          a.b = (uint8_t)e;  // the road to place with it
          any = true;
        }
      }
      if (any) add(a, best);
    }
    // The best spots again, with the rest of the draft searched (two players: to the end, every
    // reply the one that hurts you most, so the value doesn't drop later if the other plays well)
    // or placed greedily (more players): a static value can't see which good spots remain for
    // the others. Spots further down keep their static value, shifted by the average
    // change of the re-scored ones.
    std::stable_sort(ch.begin(), ch.end(), [&](const TurnPlanner::Choice& x, const TurnPlanner::Choice& y) {
      return objective(v, me, x.v) > objective(v, me, y.v);
    });
    const size_t k = std::min<size_t>(kDraftRoot, ch.size());
    std::vector<State> kids;
    for (size_t i = 0; i < k; ++i) {
      State c = v;
      Action r;
      r.type = A_SETUP_ROAD;
      r.a = ch[i].a.b;
      apply(c, ch[i].a, rng);
      apply(c, r, rng);
      kids.push_back(c);
    }
    std::vector<Vec> vals;
    if (draftSearched(v)) vals = draftValues(kids, me, ev, pool, prm);
    else
      for (const State& c : kids) vals.push_back(planner.setupAfter(c, me, me));
    Vec shift{};
    float bestO = -1.0f;
    for (size_t i = 0; i < k; ++i) {
      const Vec& full = vals[i];
      for (int p = 0; p < MAXP; ++p) shift[p] += (full[p] - ch[i].v[p]) / k;
      ch[i].v = full;
      if (objective(v, me, full) > bestO) {
        bestO = objective(v, me, full);
        now = full;  // the position is worth its best spot
      }
    }
    for (size_t i = k; i < ch.size(); ++i)
      for (int p = 0; p < MAXP; ++p) ch[i].v[p] = std::clamp(ch[i].v[p] + shift[p], 0.0f, 1.0f);
    if (ch.empty()) now = planner.setupValue(v, me);
  } else if (v.phase == PH_SETUP_ROAD) {
    std::vector<Action> acts;
    legalActions(v, acts);
    std::vector<State> kids;
    for (auto& a : acts) {
      State c = v;
      apply(c, a, rng);
      kids.push_back(c);
    }
    std::vector<Vec> vals;
    if (draftSearched(v)) vals = draftValues(kids, me, ev, pool, prm);
    else
      for (const State& c : kids) vals.push_back(planner.setupAfter(c, me, me));
    float bestO = -1.0f;
    for (size_t i = 0; i < acts.size(); ++i) {
      add(acts[i], vals[i]);
      if (objective(v, me, vals[i]) > bestO) {
        bestO = objective(v, me, vals[i]);
        now = vals[i];
      }
    }
  } else if (v.phase == PH_DISCARD) {
    std::vector<Action> opts;
    enumDiscards(v, me, opts, 3000);
    for (auto& a : opts) {
      State c = v;
      apply(c, a, rng);
      add(a, evalAt(c));
    }
    now = evalAt(v);
  } else if (v.phase == PH_PREROLL || (v.phase == PH_ROBBER && v.returnPhase == PH_PREROLL)) {
    // Before the roll: rolling, or a knight's robber move (planned now, or the knight already
    // played), all judged the same way: the steal averaged over the victim's cards, then the roll
    // averaged over every total with the rest of the turn searched after each. So the robber
    // move suggested with "knight first" is the one suggested once the knight is out.
    auto robberThenRoll = [&](const State& k, const Action& a) {
      Vec acc{};
      auto addScaled = [&](const Vec& x, float w) {
        for (int p = 0; p < MAXP; ++p) acc[p] += x[p] * w;
      };
      if (a.b != NONE && handSize(k.pl[a.b]) > 0) {
        const Player& V = k.pl[a.b];
        int hs = handSize(V);
        for (int r = 0; r < 5; ++r) {
          if (!V.res[r]) continue;
          State c = k;
          Action b = a;
          b.c = (uint8_t)r;
          apply(c, b, rng);
          addScaled(c.phase == PH_OVER ? evalAt(c) : planner.nextTurnValue(c, me), (float)V.res[r] / hs);
        }
      } else {
        State c = k;
        apply(c, a, rng);
        addScaled(c.phase == PH_OVER ? evalAt(c) : planner.nextTurnValue(c, me), 1.0f);
      }
      return acc;
    };
    if (v.phase == PH_ROBBER) {
      std::vector<Action> rob;
      robberCandidates(v, me, prm.robberK, rob);
      float bestO = -1.0f;
      for (const Action& a : rob) {
        Vec x = robberThenRoll(v, a);
        add(a, x);
        if (objective(v, me, x) > bestO) bestO = objective(v, me, x), now = x;
      }
    } else {
      Action roll;
      roll.type = A_ROLL;
      now = planner.nextTurnValue(v, me);
      add(roll, now);
      if (!v.devPlayedThisTurn && v.pl[me].dev[KNIGHT]) {
        State k = v;
        Action kn;
        kn.type = A_KNIGHT;
        apply(k, kn, rng);
        std::vector<Action> rob;
        robberCandidates(k, me, prm.robberK, rob);
        for (const Action& a : rob) {
          Action shown = a;  // a knight, then this robber move
          shown.type = A_KNIGHT;
          shown.a = a.a;
          shown.b = a.b;
          add(shown, robberThenRoll(k, a));
        }
      }
    }
  } else {
    // robber, main phase, road building: the turn planner's ranked root (builds, dev cards,
    // bank and port trades, offers to other players, ending the turn)
    planner.decide(v, me, rng, none, &ch);
    now = planner.value(v, me, prm.evalBudget, none);
  }
  std::stable_sort(ch.begin(), ch.end(), [&](const TurnPlanner::Choice& x, const TurnPlanner::Choice& y) {
    return objective(v, me, x.v) > objective(v, me, y.v);
  });
  if (ch.size() > 80) ch.resize(80);
  // The same position judged from the asker's seat (when someone else decides): the chances
  // shown stay in one point of view whoever's turn it is, instead of switching to the
  // decider's view (the net judges a position from two seats a few points apart).
  Vec mine = now;
  if (seat >= 0 && seat < np && seat != me && !(v.teamMode && sameTeam(v, me, seat))) {
    State w = makeView(s0, seat);
    TurnPlanner mp(ev, prm);
    const bool setup = w.phase == PH_SETUP_SETTLE || w.phase == PH_SETUP_ROAD;
    Vec a1 = mp.evalAs(w, me), a2 = mp.evalAs(w, seat);
    if (setup && draftSearched(w) && a1 == a2) {
      // nothing is hidden in the draft, and the evaluator judges alike from both seats (the
      // seats' views are averaged in 1v1): the decider's own search is the asker's too
      mine = now;
    } else if (setup && draftSearched(w)) {
      // the decider's searched choice, its outcomes judged from the asker's seat (as the
      // asker's own search judged them on their turn)
      std::vector<State> kids;
      std::vector<std::pair<float, size_t>> order;
      std::vector<Action> acts;
      legalActions(w, acts);
      for (auto& a : acts) {
        State c = w;
        apply(c, a, rng);
        float best = -1.0f;
        State bc = c;
        if (c.phase == PH_SETUP_ROAD) {
          std::vector<Action> roads;
          legalActions(c, roads);
          for (auto& r : roads) {
            State c2 = c;
            apply(c2, r, rng);
            float o2 = objective(w, me, mp.evalAs(c2, me));
            if (o2 > best) best = o2, bc = c2;
          }
        } else {
          best = objective(w, me, mp.evalAs(c, me));
        }
        if (best >= 0.0f) order.push_back({best, kids.size()}), kids.push_back(bc);
      }
      std::stable_sort(order.begin(), order.end(), [](const auto& x, const auto& y) { return x.first > y.first; });
      if (!kids.empty() && w.setupStep + 1 >= 2 * w.numPlayers) {
        mine = mp.evalAs(kids[order[0].second], seat);  // the last placement: no search left
      } else if (!kids.empty()) {
        std::vector<State> top;
        for (size_t i = 0; i < order.size() && (int)i < kDraftRoot; ++i) top.push_back(kids[order[i].second]);
        std::vector<Vec> vals = draftValues(top, seat, ev, pool, prm);
        float bestO = -1.0f;
        for (const Vec& x : vals)
          if (objective(w, me, x) > bestO) bestO = objective(w, me, x), mine = x;
      }
    } else if (setup) mine = mp.setupValue(w, seat);
    else if (w.phase == PH_PREROLL) mine = mp.nextTurnValue(w, seat);
    else if (w.phase == PH_DISCARD) mine = mp.evalAs(w, seat);
    else mine = mp.value(w, seat, prm.evalBudget, none);
  }
  o << "{\"decider\":" << me << ",\"phase\":" << (int)v.phase << ",\"win\":[";
  for (int p = 0; p < np; ++p) o << (p ? "," : "") << now[p];
  o << "],\"mine\":[";
  for (int p = 0; p < np; ++p) o << (p ? "," : "") << mine[p];
  o << "],\"choices\":[";
  for (size_t i = 0; i < ch.size(); ++i) o << (i ? "," : "") << actionJson(ch[i].a, &ch[i].v, np);
  o << "]}";
  return o.str();
}

// Apply a move entered at the table. Random outcomes come from the request: the dice total
// (roll: b), the card drawn (buy dev: c) and the card stolen (robber or knight steal: c).
static std::string applyJson(State s, int seat, const Action& want, Rng& rng) {
  std::vector<Action> acts;
  if (want.type == A_ROLL) {
    if (s.phase != PH_PREROLL) return "{\"error\":\"rolling is only possible before the roll\"}";
    if (want.b < 2 || want.b > 12) return "{\"error\":\"dice total must be 2-12\"}";
  } else if (want.type == A_DISCARD) {
    if (s.phase != PH_DISCARD) return "{\"error\":\"nobody has to discard\"}";
    int need = s.discardNeed[decider(s)], n = 0;
    for (int r = 0; r < 5; ++r) {
      if (want.give[r] > s.pl[decider(s)].res[r]) return "{\"error\":\"not enough cards to discard that\"}";
      n += want.give[r];
    }
    if (n != need) return "{\"error\":\"wrong number of cards discarded\"}";
  } else if (want.type == A_TRADE) {
    if (!tradeValid(s, want)) return "{\"error\":\"that trade is not possible\"}";
  } else {
    legalActions(s, acts);
    bool found = false;
    for (const Action& a : acts) {
      if (a.type != want.type || a.a != want.a) continue;
      if ((want.type == A_ROBBER || want.type == A_YOP || want.type == A_MARITIME) && a.b != want.b) continue;
      found = true;
      break;
    }
    if (!found) return "{\"error\":\"that move is not legal here\"}";
  }
  Action a = want;
  if (a.type == A_BUYDEV) {
    // an unknown draw (another player's card): the type most left in the deck stands in for it
    int dist[5];
    drawDistribution(s, dist);
    if (a.c > 4 || !dist[a.c]) {
      int best = 0;
      for (int d = 1; d < 5; ++d)
        if (dist[d] > dist[best]) best = d;
      a.c = (uint8_t)best;
    }
  }
  if (a.type == A_ROBBER && a.b != NONE && handSize(s.pl[a.b]) > 0 && (a.c > 4 || !s.pl[a.b].res[a.c])) {
    // the stolen card was not given (or is impossible): take the victim's most common card
    int best = 0;
    for (int r = 1; r < 5; ++r)
      if (s.pl[a.b].res[r] > s.pl[a.b].res[best]) best = r;
    a.c = (uint8_t)best;
  }
  apply(s, a, rng);
  std::ostringstream o;
  o << "{\"fields\":\"" << writeFields(s, seat) << "\",\"winner\":" << (s.winner == NONE ? -1 : (int)s.winner)
    << ",\"stolen\":" << (int)a.c << "}";
  return o.str();
}

// Should `seat` accept `offer` from `who` (made on `who`'s turn)? Values both answers.
static std::string evalOfferJson(State s, int seat, int who, Action offer, Evaluator* ev, SearchParams prm) {
  offer.type = A_TRADE;
  offer.c = (uint8_t)seat;
  s.cur = (uint8_t)who;
  s.phase = PH_MAIN;
  s.returnPhase = PH_MAIN;
  State v = makeView(s, seat);
  for (int r = 0; r < 5; ++r)
    if (v.pl[who].res[r] < offer.give[r]) v.pl[who].res[r] = offer.give[r];
  if (!tradeValid(v, offer)) return "{\"error\":\"you don't have the cards for that trade\"}";
  TurnPlanner planner(ev, prm);
  State sa = v, sr = v;
  Rng rng(7);
  apply(sa, offer, rng);
  sa.tradesProposed++;
  sr.tradesProposed++;
  std::vector<Action> none, excl{offer};
  Vec va = planner.value(sa, seat, prm.evalBudget, none);
  Vec vr = planner.value(sr, seat, prm.evalBudget, excl);
  std::ostringstream o;
  o << "{\"accept\":[";
  for (int p = 0; p < s.numPlayers; ++p) o << (p ? "," : "") << va[p];
  o << "],\"reject\":[";
  for (int p = 0; p < s.numPlayers; ++p) o << (p ? "," : "") << vr[p];
  o << "]}";
  return o.str();
}

// Your own offer on your turn, taken by `partner`: the value of making the trade and then
// playing the rest of the turn, against playing the rest of the turn without it. Neither side
// counts on further trades with players, so the two are compared on the same terms. The partner
// accepted, so it holds the cards asked for.
static std::string evalTradeJson(State s, int seat, int partner, Action t, Evaluator* ev, SearchParams prm) {
  if (s.cur != seat || s.phase != PH_MAIN) return "{\"error\":\"only on your own turn, after the roll\"}";
  t.type = A_TRADE;
  t.c = (uint8_t)partner;
  State v = makeView(s, seat);
  for (int r = 0; r < 5; ++r)
    if (v.pl[partner].res[r] < t.get[r]) v.pl[partner].res[r] = t.get[r];
  if (!tradeValid(v, t)) return "{\"error\":\"you don't have the cards for that trade\"}";
  prm.trades = false;
  TurnPlanner planner(ev, prm);
  State sa = v, sr = v;
  Rng rng(7);
  apply(sa, t, rng);
  sa.tradesProposed++;
  sr.tradesProposed++;
  std::vector<Action> none;
  Vec va = planner.value(sa, seat, prm.evalBudget, none);
  Vec vr = planner.value(sr, seat, prm.evalBudget, none);
  std::ostringstream o;
  o << "{\"accept\":[";
  for (int p = 0; p < s.numPlayers; ++p) o << (p ? "," : "") << va[p];
  o << "],\"reject\":[";
  for (int p = 0; p < s.numPlayers; ++p) o << (p ? "," : "") << vr[p];
  o << "]}";
  return o.str();
}

static bool readAction(std::istringstream& in, Action& a) {
  int v[14];
  for (int k = 0; k < 14; ++k)
    if (!(in >> v[k])) return false;
  a.type = (uint8_t)v[0];
  a.a = (uint8_t)v[1];
  a.b = (uint8_t)v[2];
  a.c = (uint8_t)v[3];
  for (int r = 0; r < 5; ++r) a.give[r] = (uint8_t)v[4 + r], a.get[r] = (uint8_t)v[9 + r];
  return true;
}

int runBotServe() {
  std::ios::sync_with_stdio(false);
  std::string spec = "heuristic";
  SearchParams prm;
  prm.trades = false;      // on only when the host bridges domestic trades ("trades 1 ...")
  prm.useTracker = false;  // the host sends full positions; there is no event stream
  prm.setupSearch = 8;     // 1v1: search the rest of the placement draft
  std::vector<std::unique_ptr<SearchAgent>> agents(MAXP);
  Rng rng(20261206);
  std::unique_ptr<Evaluator> assistEval;  // for analyze / evaloffer
  std::vector<std::unique_ptr<Evaluator>> assistPool;  // more of them, for the setup draft search's threads
  auto agent = [&](int seat) -> SearchAgent& {
    if (!agents[seat]) {
      std::string err;
      auto ev = makePlayEvaluator(spec, &err);
      agents[seat] = std::make_unique<SearchAgent>(std::make_unique<CachedEvaluator>(std::move(ev)), prm);
    }
    return *agents[seat];
  };
  std::string line;
  while (std::getline(std::cin, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    std::istringstream in(line);
    std::string cmd;
    in >> cmd;
    std::ostringstream out;
    if (cmd == "quit") break;
    if (cmd == "config") {
      in >> spec >> prm.evalBudget;
      for (auto& a : agents) a.reset();
      assistEval.reset();
      assistPool.clear();
      std::string err;
      auto ev = makeEvaluator(spec, &err);
      out << (ev ? "ok" : "error " + err);
    } else if (cmd == "topo") {
      const Topology& t = topo();
      out << "{\"hexes\":[";
      for (int h = 0; h < NH; ++h) {
        out << (h ? "," : "") << "{\"x\":" << t.hexX[h] << ",\"y\":" << t.hexY[h] << ",\"verts\":[";
        for (int k = 0; k < 6; ++k) out << (k ? "," : "") << t.hexVert[h][k];
        out << "]}";
      }
      out << "],\"edges\":[";
      for (int e = 0; e < NE; ++e) out << (e ? "," : "") << "[" << t.edgeVert[e][0] << "," << t.edgeVert[e][1] << "]";
      // for drawing: corner coordinates, coastal edges and the current harbour edges
      out << "],\"verts\":[";
      for (int v = 0; v < NV; ++v) out << (v ? "," : "") << "[" << t.vertX[v] << "," << t.vertY[v] << "]";
      std::vector<int> hexCount(NE, 0);
      for (int h = 0; h < NH; ++h)
        for (int k = 0; k < 6; ++k) hexCount[t.edgeBetween(t.hexVert[h][k], t.hexVert[h][(k + 1) % 6])]++;
      out << "],\"coast\":[";
      bool first = true;
      for (int e = 0; e < NE; ++e)
        if (hexCount[e] == 1) out << (first ? "" : ",") << e, first = false;
      out << "],\"ports\":[";
      for (int p = 0; p < NPORTS; ++p) out << (p ? "," : "") << t.portEdge[p];
      out << "]}";
    } else if (cmd == "analyze" || cmd == "apply" || cmd == "evaloffer" || cmd == "evaltrade") {
      // analyze <budget> <fields>
      // apply <type a b c give0..4 get0..4> <fields>      -> new fields
      // evaloffer <budget> <offerer> <give0..4> <get0..4> <fields>   (give/get: the offerer's sides)
      // evaltrade <budget> <partner> <give0..4> <get0..4> <fields>   (your own offer: your sides)
      int budget = prm.evalBudget, who = 0, x = 0;
      Action a;
      bool ok = true;
      if (cmd == "analyze") ok = (bool)(in >> budget);
      else if (cmd == "apply") ok = readAction(in, a);
      else {
        ok = (bool)(in >> budget >> who);
        for (int r = 0; r < 5; ++r) ok &= (bool)(in >> x), a.give[r] = (uint8_t)x;
        for (int r = 0; r < 5; ++r) ok &= (bool)(in >> x), a.get[r] = (uint8_t)x;
      }
      State s;
      int seat = 0;
      if (!ok || !readState(in, s, seat) || seat < 0 || seat >= s.numPlayers) {
        out << "{\"error\":\"bad request\"}";
      } else {
        if (!assistEval) {
          std::string err;
          auto ev = makePlayEvaluator(spec, &err);
          if (ev) assistEval = std::make_unique<CachedEvaluator>(std::move(ev));
          // three more threads for the draft search (four in all): a few seconds at most
          for (int k = 0; k < 3 && assistEval; ++k) {
            auto e2 = makePlayEvaluator(spec, &err);
            if (e2) assistPool.push_back(std::make_unique<CachedEvaluator>(std::move(e2)));
          }
        }
        std::vector<Evaluator*> pool;
        for (auto& e : assistPool) pool.push_back(e.get());
        SearchParams ap = prm;
        ap.evalBudget = std::max(50, budget);
        ap.trades = true;
        if (!assistEval) out << "{\"error\":\"no evaluator\"}";
        else if (cmd == "analyze") out << analyzeJson(s, seat, assistEval.get(), pool, ap, rng);
        else if (cmd == "apply") out << applyJson(s, seat, a, rng);
        else if (who < 0 || who >= s.numPlayers || who == seat) out << "{\"error\":\"bad trading partner\"}";
        else if (cmd == "evaltrade") out << evalTradeJson(s, seat, who, a, assistEval.get(), ap);
        else out << evalOfferJson(s, seat, who, a, assistEval.get(), ap);
      }
    } else if (cmd == "rules") {
      int r[4];
      bool ok = (bool)(in >> r[0] >> r[1] >> r[2] >> r[3]) && r[0] >= 3 && r[0] <= 30 && r[1] >= 3 && r[1] <= 30;
      if (ok) for (int k = 0; k < 4; ++k) g_rules[k] = r[k];
      out << (ok ? "ok" : "error bad rules");
    } else if (cmd == "dice") {
      std::string first;
      in >> first;
      if (first == "fresh") {
        g_diceSet = false;
        out << "ok";
      } else {
        DiceDeck d;
        diceFresh(d);
        int x, n = 0, cards = 0;
        bool ok = true;
        std::istringstream rest(first + " " + std::string(std::istreambuf_iterator<char>(in), {}));
        for (int t = 2; t <= 12 && ok; ++t) {
          ok = (bool)(rest >> x) && x >= 0 && x <= 6;
          if (ok) d.left[t - 2] = (uint8_t)x, cards += x;
        }
        d.cards = (uint8_t)cards;
        ok = ok && (bool)(rest >> n) && n >= 0 && n <= 5;
        for (int i = 0; i < n && ok; ++i) {
          ok = (bool)(rest >> x) && x >= 2 && x <= 12;
          if (ok) d.recent[i] = (uint8_t)x;
        }
        d.nRecent = (uint8_t)n;
        for (int i = 0; i < MAXP && ok; ++i) {
          ok = (bool)(rest >> x) && x >= 0 && x <= 255;
          if (ok) d.sevens[i] = (uint8_t)x;
        }
        int holder = -1, streak = 0, thrown = 0;
        ok = ok && (bool)(rest >> holder >> streak >> thrown) && holder >= -1 && holder < MAXP && streak >= 0 &&
             streak <= 255 && thrown >= 0 && thrown < 16;
        d.streakHolder = holder < 0 ? NONE : (uint8_t)holder;
        d.streakCount = (uint8_t)streak;
        d.thrown = (uint8_t)thrown;
        if (ok) g_dice = d;
        g_diceSet = ok;  // a deck that can't be read counts as unknown (fresh), not the last one sent
        out << (ok ? "ok" : "error bad dice");
      }
    } else if (cmd == "dicerolls") {
      State t;
      diceFresh(t.dice);
      int n = -1, seat = 0, total = 0;
      bool ok = (bool)(in >> n) && n >= 0 && n <= 2000;
      for (int i = 0; i < n && ok; ++i) {
        ok = (bool)(in >> seat >> total) && seat >= 0 && seat < MAXP && total >= 2 && total <= 12;
        if (ok) diceRecord(t, seat, total);
      }
      if (ok) g_dice = t.dice;
      g_diceSet = ok;
      out << (ok ? "ok" : "error bad dice rolls");
    } else if (cmd == "ports") {
      int e[NPORTS];
      bool ok = true;
      for (int p = 0; p < NPORTS; ++p) ok &= (bool)(in >> e[p]) && e[p] >= 0 && e[p] < NE;
      if (ok) setPortEdges(e);
      out << (ok ? "ok" : "error bad ports");
    } else if (cmd == "legal") {
      // our legal moves for a position (for checking a bridge's translation)
      State s;
      int seat = 0;
      if (!readState(in, s, seat)) {
        out << "error bad state";
      } else {
        std::vector<Action> acts;
        if (s.phase != PH_DISCARD) legalActions(s, acts);
        for (size_t i = 0; i < acts.size(); ++i)
          out << (i ? ";" : "") << (int)acts[i].type << " " << (int)acts[i].a << " " << (int)acts[i].b;
      }
    } else if (cmd == "param") {
      std::string name;
      double val = 0;
      in >> name >> val;
      bool ok = true;
      if (name == "respond") prm.respondBudget = (int)val;
      else if (name == "accept-margin") prm.acceptMargin = (float)val;
      else if (name == "accept-rel") prm.acceptRel = (float)val;
      else if (name == "accept-free") prm.acceptFree = (int)val;
      else if (name == "trade-margin") prm.tradeMargin = (float)val;
      else if (name == "tradecands") prm.maxTradeCands = (int)val;
      else if (name == "wide-trades") prm.wideTrades = (int)val;
      else ok = false;
      for (auto& a : agents) a.reset();
      out << (ok ? "ok" : "error unknown param");
    } else if (cmd == "trades") {
      int on = 0, maxGive = 99;
      in >> on >> maxGive;
      prm.trades = on != 0;
      prm.maxGive = maxGive;
      for (auto& a : agents) a.reset();
      out << "ok";
    } else if (cmd == "respond" || cmd == "rejected") {
      State s;
      int seat = 0;
      if (!readState(in, s, seat) || seat < 0 || seat >= s.numPlayers) {
        out << "error bad state";
      } else {
        Action offer;
        offer.type = A_TRADE;
        int who = 0, x = 0;
        bool ok = true;
        if (cmd == "respond") ok &= (bool)(in >> who);
        for (int r = 0; r < 5; ++r) ok &= (bool)(in >> x), offer.give[r] = (uint8_t)x;
        for (int r = 0; r < 5; ++r) ok &= (bool)(in >> x), offer.get[r] = (uint8_t)x;
        if (cmd == "rejected") ok &= (bool)(in >> who);
        if (!ok || who < 0 || who >= s.numPlayers) {
          out << "error bad offer";
        } else {
          SearchAgent& ag = agent(seat);
          if (cmd == "respond") {
            // the offer is made on the offerer's turn, after the roll
            offer.c = (uint8_t)seat;
            s.cur = (uint8_t)who;
            s.phase = PH_MAIN;
            s.returnPhase = PH_MAIN;
            out << (ag.acceptTrade(s, offer, seat, rng) ? "1" : "0");
          } else {
            offer.c = (uint8_t)who;
            ag.tradeRejected(s, offer);
            out << "ok";
          }
        }
      }
    } else if (cmd == "decide") {
      State s;
      int seat = 0;
      if (!readState(in, s, seat) || seat < 0 || seat >= s.numPlayers) {
        out << "error bad state";
      } else {
        int proposed = 0;
        if (in >> proposed) s.tradesProposed = (uint8_t)proposed;
        Action a = agent(seat).act(s, rng);
        out << (int)a.type << " " << (int)a.a << " " << (int)a.b << " " << (int)a.c;
        for (int r = 0; r < 5; ++r) out << " " << (int)a.give[r];
        for (int r = 0; r < 5; ++r) out << " " << (int)a.get[r];
      }
    } else {
      out << "error unknown command";
    }
    std::cout << out.str() << "\n" << std::flush;
  }
  return 0;
}

}  // namespace catanai
