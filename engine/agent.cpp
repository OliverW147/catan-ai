#include "agent.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace catanai {

static Rng g_forced(99);  // used only for applies whose outcome is fully specified

// ---------------------------------------------------------------- random

Action RandomAgent::act(const State& s, Rng& rng) {
  std::vector<Action> acts;
  legalActions(s, acts);
  if (s.phase == PH_MAIN && acts.size() > 1 && rng.uniform() < 0.3) {
    for (auto& a : acts)
      if (a.type == A_END) return a;
  }
  return acts[rng.below((uint32_t)acts.size())];
}

// ---------------------------------------------------------------- search agent

Vec SearchAgent::ev(const State& s, int persp) { return planner_.evalAs(s, persp); }

static int pickSoftmax(const std::vector<float>& sc, float temp, Rng& rng) {
  int best = (int)(std::max_element(sc.begin(), sc.end()) - sc.begin());
  if (temp <= 0.0f || sc.size() < 2) return best;
  float mx = sc[best];
  std::vector<double> w(sc.size());
  double tot = 0;
  for (size_t i = 0; i < sc.size(); ++i) {
    w[i] = std::exp((sc[i] - mx) / temp);
    tot += w[i];
  }
  double r = rng.uniform() * tot;
  for (size_t i = 0; i < sc.size(); ++i) {
    r -= w[i];
    if (r <= 0) return (int)i;
  }
  return best;
}

Action SearchAgent::setupSettle(const State& v, int me, Rng& rng) {
  const Topology& t = topo();
  std::vector<Action> cand;
  std::vector<int> roads;
  std::vector<float> sc;
  for (int vx = 0; vx < NV; ++vx) {
    if (!settleSpotFree(v, vx)) continue;
    Action a;
    a.type = A_SETUP_SETTLE;
    a.a = (uint8_t)vx;
    State c1 = v;
    apply(c1, a, g_forced);
    for (int j = 0; j < t.vertEdgeN[vx]; ++j) {
      int e = t.vertEdge[vx][j];
      if (c1.eOwn[e]) continue;
      State c2 = c1;
      Action r;
      r.type = A_SETUP_ROAD;
      r.a = (uint8_t)e;
      apply(c2, r, g_forced);
      Vec val = ev(c2, me);
      cand.push_back(a);
      roads.push_back(e);
      sc.push_back(objective(v, me, val));
    }
  }
  if (prm_.setupSearch > 0 && ((v.numPlayers == 2 && !v.teamMode) || prm_.setupDepth > 0) &&
      v.setupStep + 1 < 2 * v.numPlayers) {
    // Two players: the best few placements, each valued by searching the rest of the draft
    // (every later placement the one that is best for whoever places it).
    std::vector<int> order(sc.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = (int)i;
    std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return sc[x] > sc[y]; });
    int k = std::min<int>(prm_.setupSearch, (int)order.size());
    std::vector<float> sc2(k);
    for (int i = 0; i < k; ++i) {
      int ci = order[i];
      State c = v;
      apply(c, cand[ci], g_forced);
      Action r;
      r.type = A_SETUP_ROAD;
      r.a = (uint8_t)roads[ci];
      apply(c, r, g_forced);
      sc2[i] = objective(v, me, planner_.draftValue(c, me, prm_.setupDepth > 0 ? prm_.setupDepth : 8, prm_.setupSearch));
    }
    int j = pickSoftmax(sc2, prm_.setupTemp, rng);
    plannedRoad_ = roads[order[j]];
    return cand[order[j]];
  }
  if (prm_.setupPair > 0 && v.setupStep + 1 == v.numPlayers) {
    // The first of two placements in a row: a spot is worth what it makes together with the best
    // second spot (the second placement is then the one-step best, which is that partner).
    std::vector<int> order(sc.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = (int)i;
    std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return sc[x] > sc[y]; });
    int k = std::min<int>(prm_.setupPair, (int)order.size());
    int bestI = order[0];
    float bestO = -1.0f;
    for (int i = 0; i < k; ++i) {
      int ci = order[i];
      State c = v;
      apply(c, cand[ci], g_forced);
      Action r;
      r.type = A_SETUP_ROAD;
      r.a = (uint8_t)roads[ci];
      apply(c, r, g_forced);
      for (int vx = 0; vx < NV; ++vx) {
        if (!settleSpotFree(c, vx)) continue;
        Action a2;
        a2.type = A_SETUP_SETTLE;
        a2.a = (uint8_t)vx;
        State c1 = c;
        apply(c1, a2, g_forced);
        for (int j = 0; j < t.vertEdgeN[vx]; ++j) {
          int e = t.vertEdge[vx][j];
          if (c1.eOwn[e]) continue;
          State c2 = c1;
          Action r2;
          r2.type = A_SETUP_ROAD;
          r2.a = (uint8_t)e;
          apply(c2, r2, g_forced);
          float o = objective(v, me, ev(c2, me));
          if (o > bestO) {
            bestO = o;
            bestI = ci;
          }
        }
      }
    }
    plannedRoad_ = roads[bestI];
    return cand[bestI];
  }
  if (prm_.setupLookahead > 0 && v.setupStep + 1 < 2 * v.numPlayers) {
    // Re-score the best few placements by letting every player (this one
    // included) finish the draft greedily, then judging the final position.
    std::vector<int> order(sc.size());
    for (size_t i = 0; i < order.size(); ++i) order[i] = (int)i;
    std::stable_sort(order.begin(), order.end(), [&](int x, int y) { return sc[x] > sc[y]; });
    int k = std::min<int>(prm_.setupLookahead, (int)order.size());
    std::vector<float> sc2(k);
    for (int i = 0; i < k; ++i) {
      int ci = order[i];
      State c = v;
      apply(c, cand[ci], g_forced);
      Action r;
      r.type = A_SETUP_ROAD;
      r.a = (uint8_t)roads[ci];
      apply(c, r, g_forced);
      while (c.phase == PH_SETUP_SETTLE) greedySetup(c);
      sc2[i] = objective(v, me, ev(c, me));
    }
    int j = pickSoftmax(sc2, prm_.setupTemp, rng);
    plannedRoad_ = roads[order[j]];
    return cand[order[j]];
  }
  int k = pickSoftmax(sc, prm_.setupTemp, rng);
  plannedRoad_ = roads[k];
  return cand[k];
}

void SearchAgent::greedySetup(State& c) {
  const Topology& t = topo();
  int q = c.cur;
  float best = -1.0f;
  Action bs, br;
  for (int vx = 0; vx < NV; ++vx) {
    if (!settleSpotFree(c, vx)) continue;
    Action a;
    a.type = A_SETUP_SETTLE;
    a.a = (uint8_t)vx;
    State c1 = c;
    apply(c1, a, g_forced);
    for (int j = 0; j < t.vertEdgeN[vx]; ++j) {
      int e = t.vertEdge[vx][j];
      if (c1.eOwn[e]) continue;
      State c2 = c1;
      Action r;
      r.type = A_SETUP_ROAD;
      r.a = (uint8_t)e;
      apply(c2, r, g_forced);
      float o = objective(c, q, ev(c2, q));
      if (o > best) {
        best = o;
        bs = a;
        br = r;
      }
    }
  }
  apply(c, bs, g_forced);
  apply(c, br, g_forced);
}

Action SearchAgent::setupRoad(const State& v, int me, Rng& rng) {
  std::vector<Action> acts;
  legalActions(v, acts);
  for (auto& a : acts)
    if (a.a == plannedRoad_) {
      plannedRoad_ = -1;
      return a;
    }
  std::vector<float> sc;
  for (auto& a : acts) {
    State c = v;
    apply(c, a, g_forced);
    sc.push_back(objective(v, me, ev(c, me)));
  }
  return acts[pickSoftmax(sc, 0.0f, rng)];
}

Action SearchAgent::preroll(const State& s, const State& v, int me, Rng& rng) {
  Action roll;
  roll.type = A_ROLL;
  const Player& P = v.pl[me];
  if (v.devPlayedThisTurn || !P.dev[KNIGHT]) return roll;
  // Compare "keep the knight for now" against "play it before rolling": each robber move's steal
  // averaged over the victim's cards (and over the likely hands with worldAvg), then the position
  // judged as it stands, or averaged over the coming roll (prerollDice), the same way as "roll".
  const bool dice = prm_.prerollDice || v.balancedDice;  // always with balanced dice (1v1 variant: +2.5)
  float vRoll = dice ? rollAverage(v, me) : objective(v, me, ev(v, me));
  std::vector<std::pair<State, double>> ws;
  worldsFor(s, me, ws);
  std::vector<State> ks;
  for (auto& w : ws) {
    State k = w.first;
    Action kn;
    kn.type = A_KNIGHT;
    apply(k, kn, g_forced);
    if (k.phase == PH_OVER) return kn;
    ks.push_back(k);
  }
  std::vector<Action> rob;
  robberCandidates(ks[0], me, prm_.robberK, rob);
  float bestK = -1.0f;
  for (const Action& a : rob) {
    float acc = 0.0f;
    for (size_t i = 0; i < ks.size(); ++i) acc += (float)ws[i].second * robberValue(ks[i], a, me, dice);
    bestK = std::max(bestK, acc);
  }
  (void)rng;
  Action kn;
  kn.type = A_KNIGHT;
  return bestK > vRoll ? kn : roll;
}

Action SearchAgent::discard(const State& v, int me, Rng& rng) {
  std::vector<Action> opts;
  enumDiscards(v, me, opts, prm_.discardLimit + 1);
  if ((int)opts.size() <= prm_.discardLimit) {
    std::vector<float> sc;
    for (auto& a : opts) {
      State c = v;
      apply(c, a, g_forced);
      sc.push_back(objective(v, me, ev(c, me)));
    }
    return opts[pickSoftmax(sc, 0.0f, rng)];
  }
  // greedy: drop one card at a time
  Action out;
  out.type = A_DISCARD;
  State c = v;
  int need = v.discardNeed[me];
  for (int k = 0; k < need; ++k) {
    int bestR = -1;
    float bestV = -1.0f;
    for (int r = 0; r < 5; ++r) {
      if (!c.pl[me].res[r]) continue;
      State d = c;
      d.pl[me].res[r]--;
      d.bank[r]++;
      float val = objective(v, me, ev(d, me));
      if (val > bestV) {
        bestV = val;
        bestR = r;
      }
    }
    c.pl[me].res[bestR]--;
    c.bank[bestR]++;
    out.give[bestR]++;
  }
  return out;
}

void SearchAgent::startGame(const State& s, int seat) {
  seat_ = seat;
  tracker_.reset(s, seat);
}

void SearchAgent::observe(const State& before, const Action& a, const State& after, int actor) {
  if (prm_.useTracker && seat_ >= 0) tracker_.observe(before, a, after, actor);
}

// What this player knows: hidden dev cards removed and, with the tracker on,
// other players' hands replaced by the most likely card-counted estimate.
State SearchAgent::viewFor(const State& s, int me) const {
  State v = makeView(s, me);
  if (prm_.useTracker && me == seat_) tracker_.fill(v);
  if (prm_.diceBlind) diceFresh(v.dice);
  return v;
}

Action SearchAgent::act(const State& s, Rng& rng) {
  int me = decider(s);
  State v = viewFor(s, me);
  switch (s.phase) {
    case PH_SETUP_SETTLE: return setupSettle(v, me, rng);
    case PH_SETUP_ROAD: return setupRoad(v, me, rng);
    case PH_PREROLL: return preroll(s, v, me, rng);
    case PH_DISCARD: return discard(v, me, rng);
    default: break;
  }
  if (rejectedTurn_ != s.turn) {
    rejected_.clear();
    rejectedTurn_ = s.turn;
  }
  // a knight played before the roll: its robber move valued as preroll() valued it
  if ((prm_.prerollDice || s.balancedDice) && s.phase == PH_ROBBER && s.returnPhase == PH_PREROLL) {
    std::vector<std::pair<State, double>> ws;
    worldsFor(s, me, ws);
    std::vector<Action> rob;
    robberCandidates(ws[0].first, me, prm_.robberK, rob);
    if (!rob.empty()) {
      float best = -1.0f;
      Action pick = rob[0];
      for (const Action& a : rob) {
        float x = 0.0f;
        for (auto& w : ws) x += (float)w.second * robberValue(w.first, a, me, true);
        if (x > best) best = x, pick = a;
      }
      return pick;
    }
  }
  // robber and monopoly choices depend on the hidden hands: average over the likely ones
  const bool hidden = s.phase == PH_ROBBER ||
                      (s.phase == PH_MAIN && v.pl[me].dev[MONO] > 0 && !v.devPlayedThisTurn);
  if (prm_.worldAvg > 1 && hidden) {
    std::vector<std::pair<State, double>> ws;
    worldsFor(s, me, ws);
    if (ws.size() > 1) return decideOverWorlds(ws, me, rng);
  }
  return planner_.decide(v, me, rng, rejected_, &lastChoices_);
}

void SearchAgent::worldsFor(const State& s, int me, std::vector<std::pair<State, double>>& out) const {
  out.clear();
  if (prm_.worldAvg > 1 && prm_.useTracker && me == seat_) tracker_.views(makeView(s, me), prm_.worldAvg, 0.95, out);
  if (out.empty()) out.push_back({viewFor(s, me), 1.0});
  if (prm_.diceBlind)
    for (auto& w : out) diceFresh(w.first.dice);
}

Action SearchAgent::decideOverWorlds(const std::vector<std::pair<State, double>>& ws, int me, Rng& rng) {
  struct Agg {
    Action a;
    double score = 0.0, weight = 0.0;
    Vec v{};
  };
  std::vector<Agg> agg;
  std::vector<TurnPlanner::Choice> ch;
  for (const auto& [view, w] : ws) {
    planner_.decide(view, me, rng, rejected_, &ch);
    for (const auto& c : ch) {
      Agg* e = nullptr;
      for (auto& x : agg)
        if (x.a.sameAs(c.a)) e = &x;
      if (!e) {
        agg.push_back(Agg{c.a});
        e = &agg.back();
      }
      e->score += w * objective(view, me, c.v);
      e->weight += w;
      for (int p = 0; p < MAXP; ++p) e->v[p] += (float)w * c.v[p];
    }
  }
  // only options open in every world (an offer the top world's partner could afford may not be)
  std::vector<int> ok;
  for (size_t i = 0; i < agg.size(); ++i)
    if (agg[i].weight > 1.0 - 1e-6) ok.push_back((int)i);
  if (ok.empty()) return planner_.decide(ws[0].first, me, rng, rejected_, &lastChoices_);
  std::stable_sort(ok.begin(), ok.end(), [&](int x, int y) { return agg[x].score > agg[y].score; });
  lastChoices_.clear();
  for (int i : ok) lastChoices_.push_back({agg[i].a, agg[i].v});
  if (prm_.eps > 0.0f && ok.size() > 1 && rng.uniform() < prm_.eps) {
    int k = (int)std::min<size_t>(3, ok.size());
    return agg[ok[rng.below(k)]].a;
  }
  return agg[ok[0]].a;
}

float SearchAgent::rollAverage(const State& c, int me) {
  static const int ways[13] = {0, 0, 1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1};
  double odds[13];
  for (int d = 0; d < 13; ++d) odds[d] = ways[d] / 36.0;
  if (c.balancedDice) diceOdds(c, c.cur, odds);
  float acc = 0.0f;
  for (int d = 2; d <= 12; ++d) {
    if (odds[d] <= 0.0) continue;
    State x = c;
    Action roll;
    roll.type = A_ROLL;
    roll.b = (uint8_t)d;
    apply(x, roll, g_forced);
    if (x.phase == PH_DISCARD) resolveDiscardsGreedy(x, ev_.get());
    acc += (float)odds[d] * objective(c, me, ev(x, me));
  }
  return acc;
}

float SearchAgent::robberValue(const State& k, const Action& a, int me, bool roll) {
  auto val = [&](const State& c) {
    return (roll && c.phase == PH_PREROLL) ? rollAverage(c, me) : objective(k, me, ev(c, me));
  };
  if (a.b != NONE && handSize(k.pl[a.b]) > 0) {
    const Player& V = k.pl[a.b];
    const int hs = handSize(V);
    float acc = 0.0f;
    for (int r = 0; r < 5; ++r) {
      if (!V.res[r]) continue;
      State c = k;
      Action b = a;
      b.c = (uint8_t)r;
      apply(c, b, g_forced);
      acc += val(c) * V.res[r] / hs;
    }
    return acc;
  }
  State c = k;
  apply(c, a, g_forced);
  return val(c);
}

bool SearchAgent::acceptTrade(const State& s, const Action& offer, int me, Rng& rng) {
  (void)rng;
  if (!tradeValid(s, offer)) return false;
  State v = viewFor(s, me);
  // our estimate of the proposer's hand might not cover the offer; trust what they offered
  for (int r = 0; r < 5; ++r)
    if (v.pl[s.cur].res[r] < offer.give[r]) v.pl[s.cur].res[r] = offer.give[r];
  if (!tradeValid(v, offer)) return false;
  State sa = v;
  apply(sa, offer, g_forced);
  sa.tradesProposed++;
  State sr = v;
  sr.tradesProposed++;
  std::vector<Action> none;
  std::vector<Action> excl{offer};
  Vec va = planner_.value(sa, me, prm_.respondBudget, none);
  Vec vr = planner_.value(sr, me, prm_.respondBudget, excl);
  float gain = objective(v, me, va) - objective(v, me, vr);
  // A teammate's offer is made in good faith: any gain for the team is enough.
  if (sameTeam(v, me, s.cur)) return gain > 0.0f;
  // Offers are chosen by the offerer, so the ones that reach us are biased towards our estimate's
  // errors in their favour, the more so the more offers it makes: past the first few offers from
  // one player in a turn, a trade must clear a margin (guards against being probed into bad trades).
  if (offerTurn_ != s.turn) {
    offerCount_.fill(0);
    offerTurn_ = s.turn;
  }
  int k = ++offerCount_[s.cur];
  float margin = k > prm_.acceptFree ? prm_.acceptMargin : 0.0f;
  float theirs = objective(v, s.cur, va) - objective(v, s.cur, vr);
  return gain > margin + prm_.acceptRel * std::max(0.0f, theirs);
}

void SearchAgent::tradeRejected(const State& s, const Action& offer) {
  if (rejectedTurn_ != s.turn) {
    rejected_.clear();
    rejectedTurn_ = s.turn;
  }
  rejected_.push_back(offer);
}

// ---------------------------------------------------------------- game loop

GameStats playGame(State& s, Agent* const* seats, Rng& rng, int maxTurns,
                   const std::function<void(const State&)>& onRecord, bool verbose,
                   const std::function<void(const State&)>& onDecide) {
  GameStats gs;
  int actionsThisTurn = 0;
  int lastTurn = -1;
  for (int i = 0; i < s.numPlayers; ++i) seats[i]->startGame(s, i);
  auto applyAll = [&](const Action& a, int actor) {
    State before = s;
    apply(s, a, rng);
    for (int i = 0; i < s.numPlayers; ++i) seats[i]->observe(before, a, s, actor);
  };
  while (s.phase != PH_OVER) {
    if (s.turn > maxTurns) {
      s.winner = NONE;
      s.phase = PH_OVER;
      break;
    }
    if (s.turn != lastTurn) {
      lastTurn = s.turn;
      actionsThisTurn = 0;
    }
    int d = decider(s);
    Action a;
    if (s.phase == PH_MAIN && ++actionsThisTurn > 80) {
      a.type = A_END;  // guard against pathological loops
    } else {
      if (onDecide) onDecide(s);
      a = seats[d]->act(s, rng);
    }
    if (a.type == A_TRADE) {
      gs.tradesProposed++;
      s.tradesProposed++;
      bool ok = tradeValid(s, a) && seats[a.c]->acceptTrade(s, a, a.c, rng);
      if (verbose) printf("  P%d proposes %s -> %s\n", d, actionStr(a).c_str(), ok ? "accepted" : "rejected");
      if (ok) {
        applyAll(a, d);
        gs.tradesAccepted++;
      } else {
        seats[d]->tradeRejected(s, a);
      }
      continue;
    }
    if (a.type == A_ROLL && a.b == 0 && s.balancedDice) a.b = (uint8_t)diceDraw(s, d, rng);
    applyAll(a, d);
    if (verbose) {
      if (a.type == A_ROLL) printf("  P%d rolls %d\n", d, s.lastRoll);
      else printf("  P%d %s\n", d, actionStr(a).c_str());
    }
    if (onRecord && s.phase != PH_OVER && (a.type == A_END || a.type == A_SETUP_ROAD)) onRecord(s);
  }
  gs.winner = s.winner;
  gs.turns = s.turn;
  return gs;
}

}  // namespace catanai
