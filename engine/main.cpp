// Command line front end.
//   catan test                         rules self-tests and random-game fuzzing
//   catan bench   --a SPEC             speed of self-play games
//   catan selfplay --a SPEC --games N --out FILE
//   catan arena   --a SPEC --b SPEC --games N
//   catan show    --a SPEC             print one game move by move
// SPEC is "heuristic" or a path to a .net file.
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "agent.h"
#include "features.h"
#include "sample.h"
#include "tracker.h"

using namespace catanai;

namespace catanai {
int runServe();
int runBotServe();
}

struct Args {
  std::map<std::string, std::string> kv;
  std::string get(const std::string& k, const std::string& d) const {
    auto it = kv.find(k);
    return it == kv.end() ? d : it->second;
  }
  int i(const std::string& k, int d) const { return std::stoi(get(k, std::to_string(d))); }
  double f(const std::string& k, double d) const { return std::stod(get(k, std::to_string(d))); }
};

static Args parse(int argc, char** argv, int from) {
  Args a;
  for (int k = from; k < argc; ++k) {
    std::string s = argv[k];
    if (s.rfind("--", 0) == 0) {
      std::string key = s.substr(2);
      if (k + 1 < argc && std::string(argv[k + 1]).rfind("--", 0) != 0) a.kv[key] = argv[++k];
      else a.kv[key] = "1";
    }
  }
  return a;
}

static double now() {
  using namespace std::chrono;
  return duration<double>(steady_clock::now().time_since_epoch()).count();
}

static SearchParams paramsFrom(const Args& a, const std::string& prefix = "") {
  SearchParams p;
  p.evalBudget = a.i(prefix + "budget", p.evalBudget);
  p.expandK = a.i(prefix + "expand", p.expandK);
  p.robberK = a.i(prefix + "robberk", p.robberK);
  p.trades = a.i(prefix + "trades", 1) != 0;
  p.maxTradeCands = a.i(prefix + "tradecands", p.maxTradeCands);
  p.wideTrades = a.i(prefix + "wide-trades", p.wideTrades);
  p.maxOffers = a.i(prefix + "max-offers", p.maxOffers);
  p.respondBudget = a.i(prefix + "respond", p.respondBudget);
  p.acceptMargin = (float)a.f(prefix + "accept-margin", p.acceptMargin);
  p.acceptFree = a.i(prefix + "accept-free", p.acceptFree);
  p.tradeMargin = (float)a.f(prefix + "trade-margin", p.tradeMargin);
  p.acceptRel = (float)a.f(prefix + "accept-rel", p.acceptRel);
  p.eps = (float)a.f(prefix + "eps", 0.0);
  p.setupTemp = (float)a.f(prefix + "setup-temp", 0.0);
  p.setupLookahead = a.i(prefix + "setup-look", 0);
  p.setupPair = a.i(prefix + "setup-pair", 0);
  p.setupSearch = a.i(prefix + "setup-search", 0);
  p.setupDepth = a.i(prefix + "setup-depth", 0);
  p.useTracker = a.i(prefix + "tracker", 1) != 0;
  p.worldAvg = a.i(prefix + "world-avg", p.worldAvg);
  p.diceBlind = a.i(prefix + "dice-blind", 0) != 0;
  p.prerollDice = a.i(prefix + "preroll-dice", p.prerollDice ? 1 : 0) != 0;
  p.deepTop = a.i(prefix + "deep", 0);
  p.deepLeafBudget = a.i(prefix + "deep-leaves", p.deepLeafBudget);
  p.deepOppBudget = a.i(prefix + "deep-opp", p.deepOppBudget);
  return p;
}

static std::unique_ptr<Agent> makeAgent(const std::string& spec, const SearchParams& p) {
  if (spec == "random") return std::make_unique<RandomAgent>();
  std::string err;
  auto ev = makeEvaluator(spec, &err);
  if (!ev) {
    fprintf(stderr, "error: %s\n", err.c_str());
    exit(1);
  }
  return std::make_unique<SearchAgent>(std::make_unique<CachedEvaluator>(std::move(ev)), p);
}

static GameOptions optionsFrom(const Args& a) {
  GameOptions o;
  o.numPlayers = a.i("players", 4);
  o.teams = a.i("teams", 0) != 0;
  o.no68Adjacent = a.i("no68", 0) != 0;
  o.spiralNumbers = a.i("spiral", 0) != 0;  // 1: numbers along the rulebook spiral
  o.vpToWin = a.i("vp", 10);
  o.discardLimit = a.i("discard", 7);
  o.friendlyRobber = a.i("friendly", 0) != 0;
  o.balancedDice = a.i("balanced", 0) != 0;
  if (a.i("variant1v1", 0)) {  // the 1v1 variant: these rules together, as its nets were trained
    if (o.numPlayers != 2) {
      fprintf(stderr, "error: --variant1v1 is for 2 players (its nets were trained for exactly that)\n");
      exit(1);
    }
    o.vpToWin = 15;
    o.discardLimit = 9;
    o.friendlyRobber = true;
    o.balancedDice = true;
    o.spiralNumbers = a.i("spiral", 1) != 0;  // numbers along the spiral
  }
  return o;
}

// ---------------------------------------------------------------- test

static int cmdTest(const Args& a) {
  const Topology& t = topo();
  int fails = 0;
  auto check = [&](bool ok, const char* what) {
    if (!ok) {
      printf("FAIL: %s\n", what);
      ++fails;
    }
  };
  // topology
  int deg2 = 0, deg3 = 0;
  for (int v = 0; v < NV; ++v) (t.vertEdgeN[v] == 2 ? deg2 : deg3)++;
  check(deg2 == 18 && deg3 == 36, "vertex degrees (18 deg-2, 36 deg-3)");
  int ports = 0;
  for (int v = 0; v < NV; ++v) ports += t.vertPort[v] >= 0;
  check(ports == 18, "18 port vertices");
  for (int k = 0; k < 12; ++k) {
    std::vector<int> seenH(NH, 0), seenV(NV, 0), seenE(NE, 0);
    for (int h = 0; h < NH; ++h) seenH[t.symHex[k][h]]++;
    for (int v = 0; v < NV; ++v) seenV[t.symVert[k][v]]++;
    for (int e = 0; e < NE; ++e) {
      if (t.symEdge[k][e] < 0) seenE[0] += 99;
      else seenE[t.symEdge[k][e]]++;
    }
    bool ok = true;
    for (int x : seenH) ok &= x == 1;
    for (int x : seenV) ok &= x == 1;
    for (int x : seenE) ok &= x == 1;
    // adjacency preserved
    for (int h = 0; h < NH; ++h)
      for (int j = 0; j < 6; ++j) {
        int v = t.hexVert[h][j];
        int hv = t.symHex[k][h], vv = t.symVert[k][v];
        bool found = false;
        for (int m = 0; m < 6; ++m) found |= t.hexVert[hv][m] == vv;
        ok &= found;
      }
    check(ok, "symmetry is a board automorphism");
  }

  // the balanced-dice deck kept in the State draws exactly what BalancedDice draws, roll for roll
  {
    Rng ra(77), rb(77), who(5);
    BalancedDice bd;
    State s;
    GameOptions o;
    o.numPlayers = 2;
    o.balancedDice = true;
    newGame(s, o, who);
    bool same = true;
    double maxOddsErr = 0.0;
    for (int i = 0; i < 200000 && same; ++i) {
      if (i % 300 == 0) {  // a new game every 300 rolls (7 counts are bytes; no game rolls that often)
        bd = BalancedDice();
        diceFresh(s.dice);
      }
      int p = (int)who.below(2);
      double odds[13];
      diceOdds(s, p, odds);
      int x = bd.draw(p, ra), y = diceDraw(s, p, rb);
      diceRecord(s, p, y);
      same = x == y;
      double sum = 0.0;
      for (int t = 2; t <= 12; ++t) sum += odds[t];
      maxOddsErr = std::max(maxOddsErr, std::abs(sum - 1.0));
    }
    check(same, "balanced dice in the State match BalancedDice");
    check(maxOddsErr < 1e-9, "balanced dice odds sum to 1");
  }

  // longest road scenarios on an empty board
  {
    Rng rng(5);
    State s;
    GameOptions o;
    newGame(s, o, rng);
    s.phase = PH_MAIN;
    s.turn = 1;
    // build a chain of 6 roads for player 0 along the coast by walking vertices
    int v = 0, prev = -1, built = 0;
    std::vector<int> path{v};
    while (built < 6) {
      int nxt = -1, e = -1;
      for (int j = 0; j < t.vertEdgeN[v]; ++j) {
        int ee = t.vertEdge[v][j];
        int w = t.edgeVert[ee][0] == v ? t.edgeVert[ee][1] : t.edgeVert[ee][0];
        if (w != prev && !s.eOwn[ee]) {
          nxt = w;
          e = ee;
          break;
        }
      }
      s.eOwn[e] = 1;
      s.pl[0].roads++;
      prev = v;
      v = nxt;
      path.push_back(v);
      ++built;
    }
    check(computeRoadLen(s, 0) == 6, "straight road of 6");
    // opponent settlement in the middle splits it into 3 + 3
    s.vOwn[path[3]] = 2;
    check(computeRoadLen(s, 0) == 3, "road broken by opponent settlement");
    s.vOwn[path[3]] = 1;
    check(computeRoadLen(s, 0) == 6, "own settlement does not break road");
    s.vOwn[path[3]] = 0;
    // a 6-cycle around one hex
    State c;
    newGame(c, o, rng);
    for (int j = 0; j < 6; ++j) {
      int e = t.edgeBetween(t.hexVert[9][j], t.hexVert[9][(j + 1) % 6]);
      c.eOwn[e] = 1;
      c.pl[0].roads++;
    }
    check(computeRoadLen(c, 0) == 6, "6-cycle counts 6");
  }

  // random-game fuzzing with invariant checks after every action
  int games = a.i("games", 3000);
  Rng rng(a.i("seed", 1));
  RandomAgent ra;
  long long actions = 0;
  int winners = 0;
  std::vector<Action> acts;
  uint16_t fi[MAX_NNZ];
  float fv[MAX_NNZ];
  int maxNnz = 0;
  for (int g = 0; g < games && fails < 10; ++g) {
    State s;
    GameOptions o;
    o.numPlayers = 2 + g % 3;
    o.teams = (o.numPlayers == 4 && g % 7 == 0);
    newGame(s, o, rng);
    while (s.phase != PH_OVER && s.turn < 3000) {
      legalActions(s, acts);
      if (acts.empty()) {
        printf("FAIL: no legal actions in phase %d\n%s", s.phase, stateSummary(s).c_str());
        ++fails;
        break;
      }
      Action x = acts[rng.below((uint32_t)acts.size())];
      if (s.phase == PH_MAIN && rng.uniform() < 0.25) x.type = A_END;
      // occasionally try a random domestic trade
      if (s.phase == PH_MAIN && rng.uniform() < 0.05) {
        Action tr;
        tr.type = A_TRADE;
        tr.c = (uint8_t)rng.below(s.numPlayers);
        tr.give[rng.below(5)] = 1;
        tr.get[rng.below(5)] = 1;
        if (tradeValid(s, tr)) x = tr;
      }
      apply(s, x, rng);
      ++actions;
      std::string err;
      if (!checkInvariants(s, &err)) {
        printf("FAIL: invariant '%s' after %s\n%s", err.c_str(), actionStr(x).c_str(), stateSummary(s).c_str());
        ++fails;
        break;
      }
      if (rng.uniform() < 0.02) {
        int n = extractFeatures(s, (int)rng.below(s.numPlayers), (int)rng.below(12), fi, fv);
        maxNnz = std::max(maxNnz, n);
        for (int k = 0; k < n; ++k)
          if (fi[k] >= NFEAT) {
            printf("FAIL: feature index out of range\n");
            ++fails;
          }
      }
    }
    if (s.phase == PH_OVER) ++winners;
  }
  printf("fuzz: %d random games, %lld actions, %d finished, max nnz %d / %d (features %d)\n", games, actions, winners,
         maxNnz, MAX_NNZ, NFEAT);

  // card trackers: the true hands must always remain possible
  {
    Rng r4(2024);
    long long checks = 0, missing = 0, hiddenSteals = 0;
    double sumP = 0, sumTop = 0;
    int maxWorlds = 0;
    std::vector<Action> acts2;
    for (int g = 0; g < 300; ++g) {
      State s;
      GameOptions o;
      o.numPlayers = 3 + g % 2;
      newGame(s, o, r4);
      std::vector<CardTracker> tr(s.numPlayers);
      for (int p = 0; p < s.numPlayers; ++p) tr[p].reset(s, p);
      while (s.phase != PH_OVER && s.turn < 400) {
        legalActions(s, acts2);
        Action x = acts2[r4.below((uint32_t)acts2.size())];
        if (s.phase == PH_MAIN && r4.uniform() < 0.25) x.type = A_END;
        if (s.phase == PH_MAIN && r4.uniform() < 0.05) {
          Action t2;
          t2.type = A_TRADE;
          t2.c = (uint8_t)r4.below(s.numPlayers);
          t2.give[r4.below(5)] = 1;
          t2.get[r4.below(5)] = 1;
          if (tradeValid(s, t2)) x = t2;
        }
        int actor = decider(s);
        State before = s;
        apply(s, x, r4);
        if (x.type == A_ROBBER && x.b != NONE) ++hiddenSteals;
        for (int p = 0; p < s.numPlayers; ++p) {
          tr[p].observe(before, x, s, actor);
          double pr = tr[p].probabilityOf(s);
          ++checks;
          if (pr <= 0) ++missing;
          sumP += pr;
          sumTop += tr[p].topProbability();
          maxWorlds = std::max(maxWorlds, tr[p].worldCount());
        }
      }
    }
    printf("tracker: %lld checks, truth missing %lld, avg P(truth) %.3f, avg top-world P %.3f, max worlds %d, %lld steals\n",
           checks, missing, sumP / checks, sumTop / checks, maxWorlds, hiddenSteals);
    check(missing == 0, "tracker never rules out the true hands");
  }

  // the feature extractor must not read other players' dev card types
  {
    Rng r2(77);
    State s;
    GameOptions o;
    newGame(s, o, r2);
    s.pl[1].dev[KNIGHT] = 2;
    s.pl[1].devCount = 2;
    State s2 = s;
    s2.pl[1].dev[KNIGHT] = 0;
    s2.pl[1].dev[VPCARD] = 2;
    uint16_t i1[MAX_NNZ], i2[MAX_NNZ];
    float v1[MAX_NNZ], v2[MAX_NNZ];
    int n1 = extractFeatures(s, 0, 0, i1, v1), n2 = extractFeatures(s2, 0, 0, i2, v2);
    bool same = n1 == n2 && !memcmp(i1, i2, n1 * 2) && !memcmp(v1, v2, n1 * 4);
    check(same, "hidden dev cards do not leak into features");
  }
  printf(fails ? "%d FAILURES\n" : "all tests passed\n", fails);
  return fails ? 1 : 0;
}

// ---------------------------------------------------------------- self-play

// "--modes 3:35,4:35,2:15,4t:15": game types (player count, "t" = 2v2 teams) with relative weights.
struct ModeSpec {
  int players;
  bool teams;
  double weight;
};

static std::vector<ModeSpec> parseModes(const Args& a) {
  std::vector<ModeSpec> out;
  std::string m = a.get("modes", "");
  if (m.empty()) {
    GameOptions o = optionsFrom(a);
    out.push_back({o.numPlayers, o.teams, 1.0});
    return out;
  }
  size_t pos = 0;
  while (pos < m.size()) {
    size_t comma = m.find(',', pos);
    std::string tok = m.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
    size_t colon = tok.find(':');
    std::string kind = tok.substr(0, colon);
    double w = colon == std::string::npos ? 1.0 : std::stod(tok.substr(colon + 1));
    ModeSpec ms{std::stoi(kind), kind.find('t') != std::string::npos, w};
    if (ms.teams) ms.players = 4;
    out.push_back(ms);
    if (comma == std::string::npos) break;
    pos = comma + 1;
  }
  return out;
}

static int cmdSelfplay(const Args& a) {
  std::string spec = a.get("a", "heuristic");
  int games = a.i("games", 1000), threads = a.i("threads", 7), maxTurns = a.i("max-turns", 500);
  double keep = a.f("keep", 0.5);
  const bool consensus = a.i("consensus", 0) != 0;
  double lambda = a.f("lambda", 1.0);  // 1 = learn from final results only
  // Rollout-labelled alternatives: at a sampled turn (or setup placement), the top
  // rollK candidate moves are each finished and played out to the end rollM times;
  // the results label those sibling positions (the comparisons the search makes).
  double rollP = a.f("roll-p", 0.0), rollSetupP = a.f("roll-setup-p", 0.0);
  int rollK = a.i("roll-k", 6), rollM = a.i("roll-m", 1);
  int rollBudget = a.i("roll-budget", a.i("budget", 400));
  std::atomic<long long> rollLabels{0};
  std::string out = a.get("out", "selfplay.bin");
  uint64_t seed = (uint64_t)a.i("seed", 1);
  GameOptions opt = optionsFrom(a);
  std::vector<ModeSpec> modes = parseModes(a);
  double modeTotal = 0;
  for (auto& m : modes) modeTotal += m.weight;
  SearchParams prm = paramsFrom(a);
  std::atomic<int> next{0}, done{0};
  std::atomic<long long> evals{0}, turns{0}, trades{0}, tradesOk{0}, noWinner{0};
  std::mutex mu;
  FILE* f = fopen(out.c_str(), "wb");
  if (!f) {
    fprintf(stderr, "cannot write %s\n", out.c_str());
    return 1;
  }
  int32_t hdr[3] = {SAMPLE_MAGIC, (int32_t)sizeof(Sample), 0};
  fwrite(hdr, 4, 3, f);
  long long written = 0;
  double t0 = now();
  std::vector<int> winsBySeat(MAXP, 0);
  auto worker = [&](int tid) {
    Rng rng(seed * 1000003ULL + tid * 7919ULL + 17);
    std::vector<std::unique_ptr<Agent>> agents;
    for (int i = 0; i < MAXP; ++i) agents.push_back(makeAgent(spec, prm));
    std::vector<Agent*> seats;
    for (auto& x : agents) seats.push_back(x.get());
    std::vector<Sample> buf;
    std::string err;
    auto valueEval = makeEvaluator(spec == "random" ? "heuristic" : spec, &err);
    // rollout players and a planner that proposes the alternatives
    SearchParams rollPrm = prm;
    rollPrm.eps = 0.0f;
    rollPrm.setupTemp = 0.0f;
    rollPrm.evalBudget = rollBudget;
    rollPrm.wideTrades = a.i("roll-wide-trades", 0);  // playouts are most of the cost; keep them lean
    std::vector<std::unique_ptr<Agent>> rollAgents;
    std::vector<Agent*> rollSeats;
    if (rollP > 0 || rollSetupP > 0)
      for (int i = 0; i < MAXP; ++i) {
        rollAgents.push_back(makeAgent(spec, rollPrm));
        rollSeats.push_back(rollAgents.back().get());
      }
    SearchParams labPrm = prm;
    labPrm.eps = 0.0f;
    std::unique_ptr<Evaluator> labEval;
    if (spec != "random") labEval = std::make_unique<CachedEvaluator>(makeEvaluator(spec, &err));
    std::unique_ptr<TurnPlanner> labeler;
    if (labEval) labeler = std::make_unique<TurnPlanner>(labEval.get(), labPrm);
    int labeledTurn = -1;
    auto onDecide = [&](const State& st) {
      if (!labeler || rollSeats.empty()) return;
      const int p = st.cur;
      std::vector<State> kids;
      std::vector<Action> none;
      if (st.phase == PH_MAIN && st.turn != labeledTurn) {
        labeledTurn = st.turn;  // only at the first main-phase decision of a turn
        if (rng.uniform() >= rollP) return;
        std::vector<TurnPlanner::Choice> ch;
        labeler->decide(makeView(st, p), p, rng, none, &ch);
        for (const auto& c : ch) {
          if ((int)kids.size() >= rollK) break;
          if (c.a.type == A_TRADE) continue;
          State k = st;
          apply(k, c.a, rng);
          for (int guard = 0; guard < 40 && k.phase != PH_OVER && k.cur == p && k.phase != PH_PREROLL; ++guard) {
            Action b = labeler->decide(makeView(k, p), p, rng, none);
            if (b.type == A_TRADE) b.type = A_END;
            apply(k, b, rng);
          }
          if (k.phase != PH_OVER && k.cur == p) forceEndTurn(k);
          kids.push_back(k);
        }
      } else if (st.phase == PH_SETUP_SETTLE) {
        if (rng.uniform() >= rollSetupP) return;
        const Topology& t = topo();
        std::vector<std::pair<float, State>> opts;
        for (int v = 0; v < NV; ++v) {
          if (!settleSpotFree(st, v)) continue;
          State c1 = st;
          Action sa;
          sa.type = A_SETUP_SETTLE;
          sa.a = (uint8_t)v;
          apply(c1, sa, rng);
          for (int j = 0; j < t.vertEdgeN[v]; ++j) {
            int e = t.vertEdge[v][j];
            if (c1.eOwn[e]) continue;
            State c2 = c1;
            Action ra;
            ra.type = A_SETUP_ROAD;
            ra.a = (uint8_t)e;
            apply(c2, ra, rng);
            opts.push_back({objective(st, p, labeler->evalAs(makeView(c2, p), p)), c2});
          }
        }
        int k = std::min<int>(rollK, (int)opts.size());
        std::partial_sort(opts.begin(), opts.begin() + k, opts.end(),
                          [](const auto& x, const auto& y) { return x.first > y.first; });
        for (int i = 0; i < k; ++i) kids.push_back(opts[i].second);
      } else {
        return;
      }
      uint64_t crn = rng.next();  // the same dice stream for every sibling
      for (const State& k : kids)
        for (int m = 0; m < rollM; ++m) {
          State c = k;
          Rng rr(crn + (uint64_t)m * 0x9E3779B97F4A7C15ULL);
          GameStats rg = playGame(c, rollSeats.data(), rr, maxTurns);
          Sample sm;
          memset(&sm, 0, sizeof sm);
          sm.s = k;
          sm.winner = (uint8_t)rg.winner;
          sm.kind = 1;
          for (int q = 0; q < MAXP; ++q)
            for (int i = 0; i < MAXP; ++i)
              sm.target[q][i] = rg.winner == NONE ? (i < k.numPlayers ? 1.0f / k.numPlayers : 0.0f)
                                                  : (i == rg.winner ? 1.0f : 0.0f);
          buf.push_back(sm);
          rollLabels++;
        }
    };
    while (true) {
      int g = next++;
      if (g >= games) break;
      GameOptions gopt = opt;
      double pick = rng.uniform() * modeTotal;
      for (auto& m : modes) {
        gopt.numPlayers = m.players;
        gopt.teams = m.teams;
        if ((pick -= m.weight) <= 0) break;
      }
      State s;
      newGame(s, gopt, rng);
      // every turn-end position with its evaluation from each player's view
      std::vector<State> pos;
      std::vector<std::array<std::array<float, MAXP>, MAXP>> vals;
      auto rec = [&](const State& st) {
        pos.push_back(st);
        std::array<std::array<float, MAXP>, MAXP> v{};
        if (lambda < 1.0)
          for (int p = 0; p < st.numPlayers; ++p) valueEval->evaluate(st, p, v[p].data());
        if (consensus && lambda < 1.0) {
          // every seat bootstraps from the mean of all seats' views: a seat's own view is
          // kinder to it (its moves were chosen to maximise it), and per-seat targets keep that
          std::array<float, MAXP> m{};
          for (int p = 0; p < st.numPlayers; ++p)
            for (int i = 0; i < MAXP; ++i) m[i] += v[p][i] / st.numPlayers;
          for (int p = 0; p < st.numPlayers; ++p) v[p] = m;
        }
        vals.push_back(v);
      };
      GameStats gs = playGame(s, seats.data(), rng, maxTurns, rec, false, onDecide);
      // TD(lambda) targets, computed backwards from the final result
      float z[MAXP] = {0, 0, 0, 0};
      if (gs.winner == NONE)
        for (int i = 0; i < gopt.numPlayers; ++i) z[i] = 1.0f / gopt.numPlayers;
      else
        z[gs.winner] = 1.0f;
      std::array<std::array<float, MAXP>, MAXP> G{};
      for (int p = 0; p < MAXP; ++p)
        for (int i = 0; i < MAXP; ++i) G[p][i] = z[i];
      for (int k = (int)pos.size() - 1; k >= 0; --k) {
        if (k + 1 < (int)pos.size())
          for (int p = 0; p < gopt.numPlayers; ++p)
            for (int i = 0; i < MAXP; ++i)
              G[p][i] = (float)((1.0 - lambda) * vals[k + 1][p][i] + lambda * G[p][i]);
        if (rng.uniform() < keep) {
          Sample sm;
          memset(&sm, 0, sizeof sm);
          sm.s = pos[k];
          sm.winner = (uint8_t)gs.winner;
          for (int p = 0; p < MAXP; ++p)
            for (int i = 0; i < MAXP; ++i) sm.target[p][i] = G[p][i];
          buf.push_back(sm);
        }
      }
      turns += gs.turns;
      trades += gs.tradesProposed;
      tradesOk += gs.tradesAccepted;
      if (gs.winner == NONE) noWinner++;
      {
        std::lock_guard<std::mutex> lk(mu);
        if (gs.winner != NONE) winsBySeat[gs.winner]++;
        if (buf.size() > 4096) {
          fwrite(buf.data(), sizeof(Sample), buf.size(), f);
          written += buf.size();
          buf.clear();
        }
        int d = ++done;
        if (d % std::max(1, games / 10) == 0 || d == games) {
          double el = now() - t0;
          printf("  selfplay %d/%d games, %.1f games/s, avg turns %.1f, trades %lld/%lld accepted\n", d, games, d / el,
                 (double)turns / d, (long long)tradesOk, (long long)trades);
          fflush(stdout);
        }
      }
    }
    std::lock_guard<std::mutex> lk(mu);
    if (!buf.empty()) {
      fwrite(buf.data(), sizeof(Sample), buf.size(), f);
      written += buf.size();
    }
  };
  std::vector<std::thread> th;
  for (int t = 0; t < threads; ++t) th.emplace_back(worker, t);
  for (auto& x : th) x.join();
  hdr[2] = (int32_t)written;
  fseek(f, 0, SEEK_SET);
  fwrite(hdr, 4, 3, f);
  fclose(f);
  printf("selfplay done: %d games, %lld samples (%lld rollout-labelled), %.1fs, no-winner %lld, wins by seat:", games,
         written, (long long)rollLabels, now() - t0, (long long)noWinner);
  for (int i = 0; i < MAXP; ++i) printf(" %d", winsBySeat[i]);
  printf("\n");
  return 0;
}

// ---------------------------------------------------------------- arena

static int cmdArena(const Args& a) {
  std::string specA = a.get("a", "heuristic"), specB = a.get("b", "heuristic");
  int boards = a.i("games", 400), threads = a.i("threads", 7), maxTurns = a.i("max-turns", 500);
  GameOptions opt = optionsFrom(a);
  // shared options apply to both; "--a-X" / "--b-X" override for one side
  Args aa = a, ab = a;
  for (auto& kv : a.kv) {
    if (kv.first.rfind("a-", 0) == 0) aa.kv[kv.first.substr(2)] = kv.second;
    if (kv.first.rfind("b-", 0) == 0) ab.kv[kv.first.substr(2)] = kv.second;
  }
  SearchParams pa = paramsFrom(aa), pb = paramsFrom(ab);
  uint64_t seed = (uint64_t)a.i("seed", 12345);
  int np = opt.numPlayers;
  // seat layouts: A in one seat (rotating). In team mode A plays team 0 (seats 0 and 2) and B team 1, swapped half the time.
  std::atomic<int> next{0};
  std::atomic<long long> winsA{0}, winsB{0}, none{0}, played{0}, turns{0}, trades{0}, tradesOk{0};
  double t0 = now();
  auto worker = [&](int tid) {
    std::vector<std::unique_ptr<Agent>> as, bs;
    for (int i = 0; i < np; ++i) {
      as.push_back(makeAgent(specA, pa));
      bs.push_back(makeAgent(specB, pb));
    }
    while (true) {
      int g = next++;
      if (g >= boards) break;
      int rotations = opt.teams ? 2 : np;
      for (int rot = 0; rot < rotations; ++rot) {
        Rng boardRng(seed + g * 7919ULL);
        State s;
        newGame(s, opt, boardRng);
        Rng rng(seed * 31 + g * 104729ULL + rot);
        std::vector<Agent*> seats(np);
        std::vector<char> isA(np, 0);
        for (int i = 0; i < np; ++i) {
          bool A = opt.teams ? ((i % 2) == rot) : (i == rot);
          isA[i] = A;
          seats[i] = A ? as[i].get() : bs[i].get();
        }
        GameStats gs = playGame(s, seats.data(), rng, maxTurns);
        played++;
        turns += gs.turns;
        trades += gs.tradesProposed;
        tradesOk += gs.tradesAccepted;
        if (gs.winner == NONE) none++;
        else if (isA[gs.winner]) winsA++;
        else winsB++;
      }
      (void)tid;
    }
  };
  std::vector<std::thread> th;
  for (int t = 0; t < threads; ++t) th.emplace_back(worker, t);
  for (auto& x : th) x.join();
  long long n = played;
  double expA = opt.teams ? 0.5 : 1.0 / np;
  double pA = (double)winsA / n;
  double se = std::sqrt(pA * (1 - pA) / n);
  printf("arena: A=%s vs B=%s, %d players%s, %lld games in %.1fs\n", specA.c_str(), specB.c_str(), np,
         opt.teams ? " (2v2)" : "", n, now() - t0);
  printf("  A win rate %.3f +- %.3f (fair share %.3f), B wins %lld, no winner %lld, avg turns %.1f, trades %lld/%lld\n",
         pA, 1.96 * se, expA, (long long)winsB, (long long)none, (double)turns / n, (long long)tradesOk,
         (long long)trades);
  printf("RESULT %.5f %.5f %lld\n", pA, 1.96 * se, n);
  return 0;
}

// ---------------------------------------------------------------- bench / show

static int cmdBench(const Args& a) {
  std::string spec = a.get("a", "heuristic");
  int games = a.i("games", 20);
  GameOptions opt = optionsFrom(a);
  SearchParams prm = paramsFrom(a);
  Rng rng(a.i("seed", 3));
  std::vector<std::unique_ptr<Agent>> agents;
  for (int i = 0; i < opt.numPlayers; ++i) agents.push_back(makeAgent(spec, prm));
  std::vector<Agent*> seats;
  for (auto& x : agents) seats.push_back(x.get());
  double t0 = now();
  long long turns = 0, calls0 = 0;
  for (int g = 0; g < games; ++g) {
    State s;
    newGame(s, opt, rng);
    GameStats gs = playGame(s, seats.data(), rng, 500);
    turns += gs.turns;
  }
  double el = now() - t0;
  long long calls = 0, lookups = 0;
  for (auto& x : agents)
    if (auto* sa = dynamic_cast<SearchAgent*>(x.get())) {
      lookups += sa->evaluator()->calls;
      if (auto* ce = dynamic_cast<CachedEvaluator*>(sa->evaluator())) calls += ce->inner()->calls;
      else calls += sa->evaluator()->calls;
    }
  printf("cache: %lld lookups, %lld evaluations (%.0f%% hits)\n", lookups, calls,
         lookups ? 100.0 * (lookups - calls) / lookups : 0.0);
  (void)calls0;
  printf("bench %s: %d games in %.2fs (%.3f s/game, single thread), avg turns %.1f, %.0f evals/game, %.2f us/eval\n",
         spec.c_str(), games, el, el / games, (double)turns / games, (double)calls / games, el * 1e6 / std::max(1LL, calls));
  return 0;
}

static int cmdEvalBench(const Args& a) {
  // time feature extraction and network forward pass separately on real positions
  Rng rng(1);
  RandomAgent ra;
  std::vector<State> states;
  for (int g = 0; g < 20; ++g) {
    State s;
    GameOptions o;
    newGame(s, o, rng);
    std::vector<Action> acts;
    while (s.phase != PH_OVER && s.turn < 200) {
      legalActions(s, acts);
      apply(s, acts[rng.below((uint32_t)acts.size())], rng);
      if (s.phase == PH_PREROLL) states.push_back(s);
    }
  }
  uint16_t fi[MAX_NNZ];
  float fv[MAX_NNZ];
  int reps = a.i("reps", 20);
  double t0 = now();
  long long nnzTot = 0;
  for (int r = 0; r < reps; ++r)
    for (auto& s : states) nnzTot += extractFeatures(s, r % 4, 0, fi, fv);
  double tf = (now() - t0) / (reps * states.size());
  printf("features: %.2f us/position, avg nnz %.0f (%zu positions)\n", tf * 1e6, (double)nnzTot / (reps * states.size()),
         states.size());
  std::string spec = a.get("a", "");
  if (!spec.empty() && spec != "heuristic") {
    Net net;
    std::string err;
    if (!net.load(spec, &err)) {
      printf("%s\n", err.c_str());
      return 1;
    }
    std::vector<std::vector<uint16_t>> I;
    std::vector<std::vector<float>> V;
    for (auto& s : states) {
      int n = extractFeatures(s, 0, 0, fi, fv);
      I.emplace_back(fi, fi + n);
      V.emplace_back(fv, fv + n);
    }
    float lg[MAXP];
    double sink = 0;
    t0 = now();
    for (int r = 0; r < reps; ++r)
      for (size_t k = 0; k < I.size(); ++k) {
        net.forward(I[k].data(), V[k].data(), (int)I[k].size(), lg);
        sink += lg[0];
      }
    double tn = (now() - t0) / (reps * I.size());
    // incremental evaluator must agree with a from-scratch forward pass
    {
      auto shared = std::make_shared<Net>(net);
      NetEvaluator inc(shared);
      Rng r3(9);
      double maxDiff = 0;
      for (int k = 0; k < 20000; ++k) {
        const State& s = states[r3.below((uint32_t)states.size())];
        int persp = (int)r3.below(s.numPlayers);
        float o1[MAXP], lg2[MAXP];
        inc.evaluate(s, persp, o1);
        int n = extractFeatures(s, persp, 0, fi, fv);
        net.forward(fi, fv, n, lg2);
        float mx = -1e30f, e[MAXP], sum = 0;
        for (int q = 0; q < s.numPlayers; ++q) mx = std::max(mx, lg2[q]);
        for (int q = 0; q < s.numPlayers; ++q) sum += (e[q] = std::exp(lg2[q] - mx));
        for (int q = 0; q < s.numPlayers; ++q)
          maxDiff = std::max(maxDiff, (double)std::fabs(o1[(persp + q) % s.numPlayers] - e[q] / sum));
      }
      printf("incremental vs full: max abs difference %.2e\n", maxDiff);
    }
    printf("forward only: %.2f us/position (H1=%d H2=%d) [%g]\n", tn * 1e6, net.H1, net.H2, sink * 1e-30);
  }
  if (!spec.empty()) {
    std::string err;
    auto ev = makeEvaluator(spec, &err);
    if (!ev) {
      printf("%s\n", err.c_str());
      return 1;
    }
    float out[MAXP];
    t0 = now();
    for (int r = 0; r < reps; ++r)
      for (auto& s : states) ev->evaluate(s, r % 4, out);
    double te = (now() - t0) / (reps * states.size());
    printf("full evaluation (%s): %.2f us/position\n", spec.c_str(), te * 1e6);
  }
  return 0;
}

static int cmdShow(const Args& a) {
  std::string spec = a.get("a", "heuristic");
  GameOptions opt = optionsFrom(a);
  SearchParams prm = paramsFrom(a);
  Rng rng(a.i("seed", 3));
  std::vector<std::unique_ptr<Agent>> agents;
  for (int i = 0; i < opt.numPlayers; ++i) agents.push_back(makeAgent(i == 0 ? spec : a.get("b", spec), prm));
  std::vector<Agent*> seats;
  for (auto& x : agents) seats.push_back(x.get());
  State s;
  newGame(s, opt, rng);
  printf("board:");
  for (int h = 0; h < NH; ++h) printf(" %s%d", RES_NAME[s.hexRes[h]], s.hexNum[h]);
  printf("\n");
  int lastTurn = -1;
  auto rec = [&](const State& st) {
    if (st.turn != lastTurn && st.turn % 10 == 0) {
      lastTurn = st.turn;
      printf("%s", stateSummary(st).c_str());
    }
  };
  GameStats gs = playGame(s, seats.data(), rng, 500, rec, true);
  printf("%swinner P%d after %d turns\n", stateSummary(s).c_str(), gs.winner == NONE ? -1 : gs.winner, gs.turns);
  return 0;
}

int main(int argc, char** argv) {
  if (argc < 2) {
    printf("usage: catan <test|bench|selfplay|arena|show> [--options]\n");
    return 1;
  }
  std::string cmd = argv[1];
  Args a = parse(argc, argv, 2);
  if (cmd == "test") return cmdTest(a);
  if (cmd == "selfplay") return cmdSelfplay(a);
  if (cmd == "arena") return cmdArena(a);
  if (cmd == "bench") return cmdBench(a);
  if (cmd == "show") return cmdShow(a);
  if (cmd == "evalbench") return cmdEvalBench(a);
  if (cmd == "serve") return runServe();
  if (cmd == "botserve") return runBotServe();
  printf("unknown command %s\n", cmd.c_str());
  return 1;
}
