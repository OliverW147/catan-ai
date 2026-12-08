#include "search.h"

#include <algorithm>
#include <numeric>

namespace catanai {

static Rng g_noRng(12345);  // chance outcomes in search are always forced; this is never consulted

static inline void addScaled(std::array<float, MAXP>& acc, const std::array<float, MAXP>& v, float w) {
  for (int i = 0; i < MAXP; ++i) acc[i] += v[i] * w;
}

void robberCandidates(const State& s, int me, int k, std::vector<Action>& out) {
  std::vector<Action> acts;
  legalActions(s, acts);  // s.phase must be PH_ROBBER
  const Topology& t = topo();
  int maxVP = 0;
  for (int i = 0; i < s.numPlayers; ++i) maxVP = std::max(maxVP, publicVP(s, i));
  std::vector<std::pair<float, int>> sc;
  for (int i = 0; i < (int)acts.size(); ++i) {
    const Action& a = acts[i];
    int h = a.a;
    float score = 0.0f;
    int pp = pipsOf(s.hexNum[h]);
    for (int j = 0; j < 6; ++j) {
      int v = t.hexVert[h][j];
      int o = owner(s, v);
      if (o < 0) continue;
      float w = (float)(pp * (isCity(s, v) ? 2 : 1));
      if (sameTeam(s, o, me)) {
        score -= 2.5f * w;
      } else {
        int vp = publicVP(s, o);
        score += w * (0.6f + 0.15f * vp + (vp == maxVP ? 0.3f : 0.0f));
      }
    }
    if (a.b != NONE) score += 1.0f + 0.15f * handSize(s.pl[a.b]) + (sameTeam(s, a.b, me) ? -3.0f : 0.0f);
    sc.push_back({score, i});
  }
  std::stable_sort(sc.begin(), sc.end(), [](auto& x, auto& y) { return x.first > y.first; });
  out.clear();
  for (int i = 0; i < (int)sc.size() && i < k; ++i) out.push_back(acts[sc[i].second]);
}

const Vec* TurnPlanner::ttFind(uint64_t key) const {
  if (tt_.empty()) return nullptr;
  const size_t mask = tt_.size() - 1;
  for (size_t i = key & mask;; i = (i + 1) & mask) {
    const TTEntry& e = tt_[i];
    if (e.gen != ttGen_) return nullptr;
    if (e.key == key) return &e.v;
  }
}

void TurnPlanner::ttStore(uint64_t key, const Vec& v) {
  if ((ttUsed_ + 1) * 2 > tt_.size()) {  // keep it at most half full
    std::vector<TTEntry> old;
    old.swap(tt_);
    tt_.assign(old.empty() ? 1024 : old.size() * 2, TTEntry{0, 0, Vec{}});
    ttUsed_ = 0;
    for (const TTEntry& e : old)
      if (e.gen == ttGen_) ttStore(e.key, e.v);
  }
  const size_t mask = tt_.size() - 1;
  for (size_t i = key & mask;; i = (i + 1) & mask) {
    TTEntry& e = tt_[i];
    if (e.gen != ttGen_) {
      e = TTEntry{key, ttGen_, v};
      ++ttUsed_;
      return;
    }
    if (e.key == key) {
      e.v = v;
      return;
    }
  }
}

void TurnPlanner::ttClear() {
  ttUsed_ = 0;
  if (++ttGen_ == 0) {  // generation wrapped: really empty the table
    for (TTEntry& e : tt_) e.gen = 0;
    ttGen_ = 1;
  }
}

Vec TurnPlanner::eval(const State& s) {
  ++evals_;
  Vec v{};
  ev_->evaluate(s, persp_, v.data());
  return v;
}

Vec TurnPlanner::evalAs(const State& s, int persp) {
  persp_ = persp;
  return eval(s);
}

void resolveDiscardsGreedy(State& s, Evaluator* ev) {
  static Rng noRng(4242);
  while (s.phase == PH_DISCARD) {
    int q = decider(s);
    Action a;
    a.type = A_DISCARD;
    State c = s;
    for (int k = 0; k < s.discardNeed[q]; ++k) {
      int bestR = -1;
      float bestV = -1.0f;
      for (int r = 0; r < 5; ++r) {
        if (!c.pl[q].res[r]) continue;
        State d = c;
        d.pl[q].res[r]--;
        d.bank[r]++;
        Vec v{};
        ev->evaluate(d, q, v.data());
        float o = objective(d, q, v);
        if (o > bestV) {
          bestV = o;
          bestR = r;
        }
      }
      c.pl[q].res[bestR]--;
      c.bank[bestR]++;
      a.give[bestR]++;
    }
    apply(s, a, noRng);
  }
}

Vec TurnPlanner::nextTurnValue(const State& s, int persp) {
  if (s.phase == PH_OVER) {
    Vec v{};
    terminalValue(s, v.data());
    return v;
  }
  if (!opp_) {
    SearchParams op = prm_;
    op.trades = false;
    op.deepTop = 0;
    op.eps = 0.0f;
    opp_ = std::make_unique<TurnPlanner>(ev_, op);
  }
  static const int ways[13] = {0, 0, 1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1};
  double odds[13];
  for (int d = 0; d < 13; ++d) odds[d] = ways[d] / 36.0;
  if (s.balancedDice) diceOdds(s, s.cur, odds);  // balanced dice: the real odds of this roll
  Vec acc{};
  for (int d = 2; d <= 12; ++d) {
    if (odds[d] <= 0.0) continue;
    State c = s;
    Action roll;
    roll.type = A_ROLL;
    roll.b = (uint8_t)d;
    apply(c, roll, g_noRng);
    if (c.phase == PH_DISCARD) resolveDiscardsGreedy(c, ev_);
    std::vector<Action> none;
    Vec v = opp_->value(c, persp, prm_.deepOppBudget, none);
    addScaled(acc, v, (float)odds[d]);
  }
  return acc;
}

Vec TurnPlanner::leaf(const State& s) {
  if (deepLeaves_ && s.phase == PH_PREROLL && s.cur != planner_) {
    ++evals_;
    return nextTurnValue(s, persp_);
  }
  if (s.phase == PH_OVER || s.cur != planner_ || s.phase == PH_PREROLL || s.phase == PH_DISCARD) return eval(s);
  State c = s;
  forceEndTurn(c);
  if (deepLeaves_ && c.phase == PH_PREROLL) {
    ++evals_;
    return nextTurnValue(c, persp_);
  }
  return eval(c);
}

bool TurnPlanner::isExcluded(const Action& a) const {
  if (!excluded_) return false;
  for (const Action& x : *excluded_)
    if (x.sameAs(a)) return true;
  return false;
}

Vec TurnPlanner::childValue(const State& s, const Action& a, bool full, int depth) {
  auto val = [&](const State& c) -> Vec { return (full && !turnOver(c)) ? search(c, depth, nullptr) : leaf(c); };
  if (a.type == A_BUYDEV) {
    int dist[5];
    drawDistribution(s, dist);
    int tot = dist[0] + dist[1] + dist[2] + dist[3] + dist[4];
    Vec acc{};
    for (int t = 0; t < 5; ++t) {
      if (!dist[t]) continue;
      State c = s;
      Action b = a;
      b.c = (uint8_t)t;
      apply(c, b, g_noRng);
      addScaled(acc, val(c), (float)dist[t] / tot);
    }
    return acc;
  }
  if (a.type == A_ROBBER && a.b != NONE) {
    const Player& V = s.pl[a.b];
    int hs = handSize(V);
    if (hs > 0) {
      Vec acc{};
      for (int r = 0; r < 5; ++r) {
        if (!V.res[r]) continue;
        State c = s;
        Action b = a;
        b.c = (uint8_t)r;
        apply(c, b, g_noRng);
        addScaled(acc, val(c), (float)V.res[r] / hs);
      }
      return acc;
    }
  }
  State c = s;
  apply(c, a, g_noRng);
  if (a.type == A_TRADE) c.tradesProposed++;
  return val(c);
}

// Domestic trade offers that let the planner afford something it cannot afford now.
void TurnPlanner::genTrades(const State& s, std::vector<Action>& out) const {
  out.clear();
  const int me = s.cur, np = s.numPlayers;
  const Player& P = s.pl[me];
  bool canSettle = false;
  if (P.settlements < MAX_SETTLE)
    for (int v = 0; v < NV && !canSettle; ++v) canSettle = settleLegal(s, me, v);
  struct Target {
    const uint8_t* cost;
    bool ok;
  } targets[4] = {
      {COST_CITY, P.cities < MAX_CITY && P.settlements > 0},
      {COST_SETTLE, canSettle},
      {COST_DEV, deckSize(s) > 0},
      {COST_ROAD, P.roads < MAX_ROADS && anyRoadLegal(s, me)},
  };
  struct Cand {
    Action a;
    int giveN;
    int prio;
  };
  std::vector<Cand> cands;
  for (int ti = 0; ti < 4; ++ti) {
    const Target& T = targets[ti];
    if (!T.ok || canAfford(P, T.cost)) continue;
    uint8_t need[5], surplus[5];
    int m = 0;
    for (int r = 0; r < 5; ++r) {
      need[r] = (uint8_t)std::max(0, T.cost[r] - P.res[r]);
      surplus[r] = (uint8_t)std::max(0, P.res[r] - T.cost[r]);
      m += need[r];
    }
    if (m > 2) continue;
    for (int q = 0; q < np; ++q) {
      if (q == me) continue;
      bool has = true;
      for (int r = 0; r < 5; ++r)
        if (s.pl[q].res[r] < need[r]) has = false;
      if (!has) continue;
      bool gift = s.teamMode && sameTeam(s, me, q);
      int minG = gift ? 0 : std::max(1, m - 1), maxG = std::min(m + 1, prm_.maxGive);
      // enumerate give multisets from surplus with size in [minG, maxG]
      uint8_t g[5] = {0, 0, 0, 0, 0};
      struct Rec {
        static void go(int r, int left, uint8_t* g, const uint8_t* surplus, std::vector<uint8_t*>* sink,
                       std::vector<std::array<uint8_t, 5>>& res) {
          if (r == 5) {
            if (left == 0) res.push_back({g[0], g[1], g[2], g[3], g[4]});
            return;
          }
          for (int x = 0; x <= std::min<int>(left, surplus[r]); ++x) {
            g[r] = (uint8_t)x;
            go(r + 1, left - x, g, surplus, sink, res);
          }
          g[r] = 0;
        }
      };
      for (int k = minG; k <= maxG; ++k) {
        std::vector<std::array<uint8_t, 5>> gives;
        Rec::go(0, k, g, surplus, nullptr, gives);
        for (auto& gv : gives) {
          Action a;
          a.type = A_TRADE;
          a.c = (uint8_t)q;
          bool overlap = false;
          for (int r = 0; r < 5; ++r) {
            a.give[r] = gv[r];
            a.get[r] = need[r];
            if (gv[r] && need[r]) overlap = true;
          }
          if (overlap || !tradeValid(s, a)) continue;
          cands.push_back({a, k, ti});
        }
      }
    }
  }
  std::stable_sort(cands.begin(), cands.end(), [](const Cand& x, const Cand& y) {
    if (x.giveN != y.giveN) return x.giveN < y.giveN;
    return x.prio < y.prio;
  });
  for (auto& c : cands) {
    bool dup = false;
    for (auto& o : out)
      if (o.sameAs(c.a)) dup = true;
    if (dup || isExcluded(c.a)) continue;
    out.push_back(c.a);
    if ((int)out.size() >= prm_.maxTradeCands) break;
  }
}

// Screens every offer of one or two cards each way (to every partner holding the cards) by
// a single evaluation of the position with the turn ended right after the trade, and appends
// the best `wideTrades` that raise both our value and the partner's. genTrades only proposes
// trades that complete a build; these cover the rest (hand balance, ports, robber insurance).
void TurnPlanner::addWideTrades(const State& s, std::vector<Action>& out) {
  // the 20 bundles of one or two cards (thread-safe static initialisation)
  static const std::array<std::array<uint8_t, 5>, 20> bundles = [] {
    std::array<std::array<uint8_t, 5>, 20> b{};
    int k = 0;
    for (int i = 0; i < 5; ++i) b[k++][i] = 1;
    for (int i = 0; i < 5; ++i)
      for (int j = i; j < 5; ++j, ++k) b[k][i]++, b[k][j]++;
    return b;
  }();
  const int nb = (int)bundles.size();
  const int me = s.cur, saved = evals_;
  Vec base = leaf(s);
  float baseMe = objective(s, planner_, base);
  struct Cand {
    Action a;
    float gain;
  };
  std::vector<Cand> cands;
  for (int q = 0; q < s.numPlayers; ++q) {
    if (q == me) continue;
    float baseQ = objective(s, q, base);
    for (int gi = 0; gi < nb; ++gi) {
      const uint8_t* g = bundles[gi].data();
      if (g[0] + g[1] + g[2] + g[3] + g[4] > prm_.maxGive) continue;
      bool ok = true;
      for (int r = 0; r < 5; ++r) ok &= g[r] <= s.pl[me].res[r];
      if (!ok) continue;
      for (int ri = 0; ri < nb; ++ri) {
        const uint8_t* w = bundles[ri].data();
        Action a;
        a.type = A_TRADE;
        a.c = (uint8_t)q;
        for (int r = 0; r < 5; ++r) a.give[r] = g[r], a.get[r] = w[r];
        if (!tradeValid(s, a) || isExcluded(a)) continue;
        State c = s;
        apply(c, a, g_noRng);
        c.tradesProposed++;
        Vec v = leaf(c);
        float gain = objective(s, planner_, v) - baseMe;
        if (gain <= 0.0f || objective(s, q, v) - baseQ <= (sameTeam(s, me, q) ? 0.0f : prm_.tradeMargin)) continue;
        cands.push_back({a, gain});
      }
    }
  }
  evals_ = saved;  // the screen is cheap; it does not spend the search budget
  std::stable_sort(cands.begin(), cands.end(), [](const Cand& x, const Cand& y) { return x.gain > y.gain; });
  int added = 0;
  for (const Cand& c : cands) {
    if (added >= prm_.wideTrades) break;
    bool dup = false;
    for (const Action& o : out) dup |= o.sameAs(c.a);
    if (dup) continue;
    out.push_back(c.a);
    ++added;
  }
}

Vec TurnPlanner::search(const State& s, int depth, std::vector<Choice>* rootOut) {
  if (turnOver(s)) return leaf(s);
  uint64_t h = 0;
  if (!rootOut) {
    h = hashState(s);
    if (const Vec* hit = ttFind(h)) return *hit;
    if (evals_ >= budget_) {
      Vec v = leaf(s);
      ttStore(h, v);
      return v;
    }
  }
  if ((int)bufs_.size() <= frames_) bufs_.push_back(std::make_unique<NodeBuf>());
  NodeBuf& nb = *bufs_[frames_];
  struct FrameGuard {
    int& f;
    ~FrameGuard() { --f; }
  } guard{++frames_};
  std::vector<Action>& acts = nb.acts;
  if (s.phase == PH_ROBBER) robberCandidates(s, planner_, prm_.robberK, acts);
  else legalActions(s, acts);
  const int n = (int)acts.size();
  std::vector<Vec>& q = nb.q;
  std::vector<float>& sc = nb.sc;
  std::vector<char>&must = nb.must, &exact = nb.exact;
  q.assign(n, Vec{});
  sc.assign(n, 0.0f);
  must.assign(n, 0);
  exact.assign(n, 0);
  for (int i = 0; i < n; ++i) {
    const Action& a = acts[i];
    must[i] = (a.type == A_KNIGHT || a.type == A_ROADBUILD || s.phase == PH_ROBBER);
    exact[i] = (a.type == A_END);
    q[i] = childValue(s, a, false, depth + 1);
    sc[i] = objective(s, planner_, q[i]);
  }
  std::vector<int>& order = nb.order;
  order.resize(n);
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int x, int y) {
    if (must[x] != must[y]) return must[x] > must[y];
    return sc[x] > sc[y];
  });
  int expanded = 0;
  for (int idx : order) {
    if (exact[idx]) continue;
    if (!must[idx] && expanded >= prm_.expandK) continue;
    if (evals_ >= budget_) break;
    q[idx] = childValue(s, acts[idx], true, depth + 1);
    sc[idx] = objective(s, planner_, q[idx]);
    if (!must[idx]) ++expanded;
  }
  int bi = 0;
  for (int i = 1; i < n; ++i)
    if (sc[i] > sc[bi]) bi = i;
  Vec best = n ? q[bi] : leaf(s);
  float bestSc = n ? sc[bi] : objective(s, planner_, best);
  if (rootOut)
    for (int i = 0; i < n; ++i) rootOut->push_back({acts[i], q[i]});

  // Domestic trades (root only: every executed action triggers a fresh plan).
  if (rootOut && prm_.trades && s.phase == PH_MAIN && s.tradesProposed < prm_.maxOffers && n) {
    std::vector<Action> tc;
    genTrades(s, tc);
    if (prm_.wideTrades > 0) addWideTrades(s, tc);
    const Vec bestNon = best;
    for (const Action& t : tc) {
      if (evals_ >= budget_ + budget_ / 2) break;
      Vec v = childValue(s, t, true, depth + 1);
      int partner = t.c;
      // only offer trades the partner should accept: it must gain too
      float margin = sameTeam(s, planner_, partner) ? 0.0f : prm_.tradeMargin;
      if (objective(s, partner, v) <= objective(s, partner, bestNon) + margin) continue;
      rootOut->push_back({t, v});
      float my = objective(s, planner_, v);
      if (my > bestSc) {
        bestSc = my;
        best = v;
      }
    }
  }
  if (!rootOut) ttStore(h, best);
  return best;
}

Action TurnPlanner::decide(const State& view, int persp, Rng& rng, const std::vector<Action>& excluded,
                           std::vector<Choice>* rootOut) {
  planner_ = view.cur;
  persp_ = persp;
  evals_ = 0;
  budget_ = prm_.evalBudget;
  excluded_ = &excluded;
  ttClear();
  std::vector<Choice> local;
  std::vector<Choice>& ch = rootOut ? *rootOut : local;
  ch.clear();
  search(view, 0, &ch);
  if (ch.empty()) {
    excluded_ = nullptr;
    Action a;
    a.type = A_END;
    return a;
  }
  std::stable_sort(ch.begin(), ch.end(), [&](const Choice& x, const Choice& y) {
    return objective(view, planner_, x.v) > objective(view, planner_, y.v);
  });
  if (prm_.deepTop > 0 && ch.size() > 1 && view.phase == PH_MAIN) {
    // Re-score the most promising moves one turn deeper. For each, finish this
    // turn with the ordinary planner (so our own plan keeps its full quality),
    // then take the expected value of the next player's best turn over all
    // dice rolls. Moves with a random outcome (dev card, steal) are sampled.
    if (!sub_) {
      SearchParams sp = prm_;
      sp.deepTop = 0;
      sp.trades = false;
      sp.eps = 0.0f;
      sub_ = std::make_unique<TurnPlanner>(ev_, sp);
    }
    const int me = planner_, persp = persp_;
    // offers to other players are not re-scored: the re-scoring plays them out as accepted, and the
    // partner's acceptance was only judged one ply deep (in 1v1 that let a deeper look promote offers
    // a stronger opponent would refuse); they keep their ranking below the moves that are
    std::stable_partition(ch.begin(), ch.end(), [](const Choice& c) { return c.a.type != A_TRADE; });
    int nonTrade = 0;
    for (const Choice& c : ch) nonTrade += c.a.type != A_TRADE;
    int k = std::min<int>(prm_.deepTop, nonTrade);
    Vec shift{};  // average change of the re-scored moves, for the rest to stay on the same scale
    for (int i = 0; i < k; ++i) {
      const Action& a = ch[i].a;
      const Vec before = ch[i].v;
      bool random = a.type == A_BUYDEV || (a.type == A_ROBBER && a.b != NONE) || a.type == A_KNIGHT;
      int samples = random ? prm_.deepSamples : 1;
      Vec acc{};
      for (int smp = 0; smp < samples; ++smp) {
        State c = view;
        Action first = a;
        apply(c, first, rng);
        std::vector<Action> none;
        for (int guard = 0; guard < 40 && c.phase != PH_OVER && c.cur == me && c.phase != PH_PREROLL; ++guard) {
          Action b = sub_->decide(c, persp, rng, none);
          if (b.type == A_TRADE) b.type = A_END;
          apply(c, b, rng);
        }
        if (c.phase != PH_OVER && c.cur == me) forceEndTurn(c);
        addScaled(acc, nextTurnValue(c, persp), 1.0f / samples);
      }
      ch[i].v = acc;
      for (int q = 0; q < MAXP; ++q) shift[q] += (acc[q] - before[q]) / k;
    }
    planner_ = me;
    persp_ = persp;
    std::stable_sort(ch.begin(), ch.begin() + k, [&](const Choice& x, const Choice& y) {
      return objective(view, planner_, x.v) > objective(view, planner_, y.v);
    });
    // the moves not re-scored (offers included) move by the same average and stay below the
    // re-scored ones, so the list keeps one scale and one order (as the setup analysis does)
    if (k > 0) {
      float floor = objective(view, me, ch[k - 1].v);
      for (size_t i = k; i < ch.size(); ++i) {
        Vec& x = ch[i].v;
        for (int q = 0; q < MAXP; ++q) x[q] = std::clamp(x[q] + shift[q], 0.0f, 1.0f);
        const float excess = objective(view, me, x) - floor;
        if (excess > 0.0f) {
          int others = 0;
          for (int q = 0; q < view.numPlayers; ++q) others += !sameTeam(view, q, me);
          x[me] = std::max(0.0f, x[me] - excess);
          for (int q = 0; q < view.numPlayers; ++q)
            if (!sameTeam(view, q, me) && others) x[q] += excess / others;
        }
      }
    }
  }
  excluded_ = nullptr;
  if (prm_.eps > 0.0f && ch.size() > 1 && rng.uniform() < prm_.eps) {
    int k = (int)std::min<size_t>(3, ch.size());
    return ch[rng.below(k)].a;
  }
  return ch[0].a;
}

Vec TurnPlanner::value(const State& view, int persp, int budget, const std::vector<Action>& excluded) {
  planner_ = view.cur;
  persp_ = persp;
  evals_ = 0;
  budget_ = budget;
  excluded_ = &excluded;
  ttClear();
  Vec v;
  if (turnOver(view)) v = leaf(view);
  else {
    std::vector<Choice> ch;
    bool saved = prm_.trades;
    prm_.trades = false;
    v = search(view, 0, &ch);
    prm_.trades = saved;
  }
  excluded_ = nullptr;
  return v;
}

Vec TurnPlanner::setupValue(const State& s, int persp) {
  static Rng forced(99);  // the applies below have fully specified outcomes
  State c = s;
  while (c.phase == PH_SETUP_SETTLE || c.phase == PH_SETUP_ROAD) {
    const int q = c.cur;
    float best = -1.0f;
    State next = c;
    auto tryRoads = [&](const State& c1) {
      std::vector<Action> roads;
      legalActions(c1, roads);
      for (const Action& r : roads) {
        State c2 = c1;
        apply(c2, r, forced);
        float o = objective(c, q, evalAs(c2, q));
        if (o > best) {
          best = o;
          next = c2;
        }
      }
    };
    if (c.phase == PH_SETUP_ROAD) {
      tryRoads(c);
    } else {
      for (int vx = 0; vx < NV; ++vx) {
        if (!settleSpotFree(c, vx)) continue;
        Action a;
        a.type = A_SETUP_SETTLE;
        a.a = (uint8_t)vx;
        State c1 = c;
        apply(c1, a, forced);
        tryRoads(c1);
      }
    }
    if (best < 0.0f) break;  // nothing legal (should not happen)
    c = next;
  }
  return evalAs(c, persp);
}

Vec TurnPlanner::setupBestValue(const State& s, int persp, int topK) {
  static Rng forced(98);
  if (s.phase != PH_SETUP_SETTLE && s.phase != PH_SETUP_ROAD) return setupValue(s, persp);
  const int q = s.cur;
  struct Opt {
    float score;
    State after;
  };
  std::vector<Opt> opts;
  auto addRoads = [&](const State& c1, bool bestOnly) {
    std::vector<Action> roads;
    legalActions(c1, roads);
    Opt best{-1.0f, c1};
    for (const Action& r : roads) {
      State c2 = c1;
      apply(c2, r, forced);
      float o = objective(s, q, evalAs(c2, q));
      if (!bestOnly) opts.push_back({o, c2});
      else if (o > best.score) best = {o, c2};
    }
    if (bestOnly && best.score >= 0.0f) opts.push_back(best);
  };
  if (s.phase == PH_SETUP_ROAD) {
    addRoads(s, false);
  } else {
    for (int vx = 0; vx < NV; ++vx) {
      if (!settleSpotFree(s, vx)) continue;
      Action a;
      a.type = A_SETUP_SETTLE;
      a.a = (uint8_t)vx;
      State c1 = s;
      apply(c1, a, forced);
      addRoads(c1, true);  // each spot with its best road
    }
  }
  if (opts.empty()) return setupValue(s, persp);
  std::stable_sort(opts.begin(), opts.end(), [](const Opt& x, const Opt& y) { return x.score > y.score; });
  if ((int)opts.size() > topK) opts.resize(std::max(1, topK));
  Vec best{};
  float bestO = -1.0f;
  for (const Opt& o : opts) {
    Vec v = setupAfter(o.after, persp, q);
    float ob = objective(s, q, v);
    if (ob > bestO) {
      bestO = ob;
      best = v;
    }
  }
  return best;
}

Vec TurnPlanner::setupAfter(const State& c, int persp, int q) {
  if (c.phase == PH_SETUP_SETTLE && c.cur == q) return setupBestValue(c, persp, 8);
  return setupValue(c, persp);
}

Vec TurnPlanner::draftValue(const State& s, int persp, int depth, int width) {
  static Rng forced(97);
  if (s.phase != PH_SETUP_SETTLE && s.phase != PH_SETUP_ROAD) return evalAs(s, persp);
  if (depth <= 0) return setupValue(s, persp);
  const int q = s.cur;
  struct Opt {
    float score;
    State after;
  };
  std::vector<Opt> opts;
  auto addRoads = [&](const State& c1, bool bestOnly) {
    std::vector<Action> roads;
    legalActions(c1, roads);
    Opt best{-1.0f, c1};
    for (const Action& r : roads) {
      State c2 = c1;
      apply(c2, r, forced);
      float o = objective(s, q, evalAs(c2, q));
      if (!bestOnly) opts.push_back({o, c2});
      else if (o > best.score) best = {o, c2};
    }
    if (bestOnly && best.score >= 0.0f) opts.push_back(best);
  };
  if (s.phase == PH_SETUP_ROAD) {
    addRoads(s, false);
  } else {
    for (int vx = 0; vx < NV; ++vx) {
      if (!settleSpotFree(s, vx)) continue;
      Action a;
      a.type = A_SETUP_SETTLE;
      a.a = (uint8_t)vx;
      State c1 = s;
      apply(c1, a, forced);
      addRoads(c1, true);
    }
  }
  if (opts.empty()) return setupValue(s, persp);
  // the last placement of the draft: the game starts right after it, so the value right after
  // placing is the whole story and every option has been judged already
  if (s.setupStep + 1 >= 2 * s.numPlayers) {
    size_t b = 0;
    for (size_t i = 1; i < opts.size(); ++i)
      if (opts[i].score > opts[b].score) b = i;
    return evalAs(opts[b].after, persp);
  }
  std::stable_sort(opts.begin(), opts.end(), [](const Opt& x, const Opt& y) { return x.score > y.score; });
  if ((int)opts.size() > width) opts.resize(std::max(1, width));
  Vec best{};
  float bestO = -1.0f;
  for (const Opt& o : opts) {
    Vec v = draftValue(o.after, persp, depth - 1, width);
    float ob = objective(s, q, v);
    if (ob > bestO) {
      bestO = ob;
      best = v;
    }
  }
  return best;
}

}  // namespace catanai
