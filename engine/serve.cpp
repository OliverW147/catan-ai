// "serve" mode: a line-based protocol on stdin/stdout that lets a front end
// (gui/server.py + gui/index.html) host a game between one human and bots.
//
// Commands (one per line):
//   new <players> <humanSeat> <seed> <botSpec> <budget> <deep> <setupLook>
//   state | advance | reveal <0|1> | quit
//   act <type> <a> <b> <c> <give0..4> <get0..4>   (human move, raw Action fields)
//   respond <0|1>                                  (answer a bot's trade offer)
// Every command prints exactly one JSON object on one line.
#include <cstdio>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "agent.h"

namespace catanai {

static const char* PHASE_NAME[] = {"setup_settle", "setup_road", "preroll", "discard",
                                   "robber",       "main",       "roadbuild", "over"};
static const char* ACT_NAME[] = {"setup_settle", "setup_road", "roll",     "knight", "roadbuild", "yop",
                                 "mono",         "discard",    "robber",   "road",   "settle",    "city",
                                 "buydev",       "maritime",   "trade",    "end",    "freeroad"};
static const char* RES_LABEL[6] = {"wood", "brick", "sheep", "wheat", "ore", "desert"};
static const char* DEV_LABEL[5] = {"Knight", "Victory Point", "Road Building", "Year of Plenty", "Monopoly"};

static std::string jstr(const std::string& s) {
  std::string o = "\"";
  for (char c : s) {
    if (c == '"' || c == '\\') o += '\\';
    o += c;
  }
  return o + "\"";
}

template <typename T>
static std::string jarr(const T* a, int n) {
  std::string o = "[";
  for (int i = 0; i < n; ++i) o += (i ? "," : "") + std::to_string((int)a[i]);
  return o + "]";
}

static std::string resList(const int* r) {
  std::string o;
  for (int k = 0; k < 5; ++k)
    if (r[k] > 0) o += (o.empty() ? "" : ", ") + std::to_string(r[k]) + " " + RES_LABEL[k];
  return o.empty() ? "nothing" : o;
}

class Session {
 public:
  bool started = false;
  State s;
  int human = 0, np = 3;
  Rng rng{1};
  std::vector<std::unique_ptr<Agent>> agents;
  std::unique_ptr<Evaluator> probEval;
  std::unique_ptr<TurnPlanner> probPlanner;  // search-backed win chances for the display
  int setupLook = 0;  // the bots' setup lookahead
  bool hasOffer = false;
  Action offer;
  bool reveal = false;
  int humanTrades = 0, humanTradeTurn = -1;
  std::vector<std::string> log;

  std::string name(int p) const {
    if (p == human) return "You";
    int k = 0;
    for (int i = 0; i < np; ++i)
      if (i != human && i <= p) ++k;
    return "Bot " + std::to_string(k);
  }
  std::string hexDesc(int h) const {
    if (s.hexRes[h] == DESERT) return "the desert";
    return std::string("the ") + std::to_string(s.hexNum[h]) + " " + RES_LABEL[s.hexRes[h]];
  }

  bool start(int players, int humanSeat, uint64_t seed, const std::string& spec, int budget, int deep, int look,
             std::string* err, int rules = 0) {
    np = players;
    human = humanSeat;
    rng = Rng(seed);
    GameOptions o;
    o.numPlayers = np;
    if (rules == 1) {  // the 1v1 variant: 15 points, discard above 9, friendly robber, balanced dice, spiral numbers
      o.vpToWin = 15;
      o.discardLimit = 9;
      o.friendlyRobber = true;
      o.balancedDice = true;
      o.spiralNumbers = true;  // and lays the numbers along the rulebook spiral
    }
    newGame(s, o, rng);
    agents.clear();
    SearchParams p;
    p.evalBudget = budget;
    p.deepTop = deep;
    p.setupLookahead = look;
    setupLook = look;
    p.robberK = 4;
    p.setupSearch = 8;  // 1v1: the bots search the rest of the draft (+7 points under the 1v1 variant)
    for (int i = 0; i < np; ++i) {
      if (i == human) {
        agents.push_back(nullptr);
        continue;
      }
      auto ev = makePlayEvaluator(spec, err);
      if (!ev) return false;
      agents.push_back(std::make_unique<SearchAgent>(std::make_unique<CachedEvaluator>(std::move(ev)), p));
    }
    for (int i = 0; i < np; ++i)
      if (agents[i]) agents[i]->startGame(s, i);
    probEval = makePlayEvaluator(spec, err);
    if (!probEval) return false;
    probEval = std::make_unique<CachedEvaluator>(std::move(probEval));
    SearchParams dp;
    dp.evalBudget = 300;
    dp.trades = false;
    dp.deepOppBudget = 120;
    probPlanner = std::make_unique<TurnPlanner>(probEval.get(), dp);
    hasOffer = false;
    log.clear();
    if (rules == 1)
      log.push_back("1v1 variant rules: first to 15 points, discard only above 9 cards, nobody showing 2 points or fewer can be robbed, balanced dice.");
    log.push_back("New game: " + std::to_string(np) + " players. " +
                  (human == 0 ? std::string("You place first.") : "You are seat " + std::to_string(human + 1) + "."));
    started = true;
    return true;
  }

  // Log lines describing what `actor` just did (from the human's point of view).
  void describe(const State& before, const Action& a, int actor) {
    const State& af = s;
    std::string who = name(actor);
    auto diff = [&](int p, int* out) {
      for (int r = 0; r < 5; ++r) out[r] = af.pl[p].res[r] - before.pl[p].res[r];
    };
    switch (a.type) {
      case A_SETUP_SETTLE: log.push_back(who + " placed a settlement"); break;
      case A_SETUP_ROAD: log.push_back(who + " placed a road"); break;
      case A_ROLL: {
        log.push_back(who + " rolled " + std::to_string(af.lastRoll));
        if (af.lastRoll != 7)
          for (int p = 0; p < np; ++p) {
            int d[5];
            diff(p, d);
            int tot = d[0] + d[1] + d[2] + d[3] + d[4];
            if (tot > 0) log.push_back("  " + name(p) + " got " + resList(d));
          }
        break;
      }
      case A_DISCARD: {
        int g[5];
        for (int r = 0; r < 5; ++r) g[r] = a.give[r];
        log.push_back(who + " discarded " + resList(g));
        break;
      }
      case A_ROBBER: {
        log.push_back(who + " moved the robber to " + hexDesc(a.a));
        if (a.b != NONE) {
          int d[5];
          diff(actor, d);
          int r = -1;
          for (int k = 0; k < 5; ++k)
            if (d[k] > 0) r = k;
          if (r >= 0 && (actor == human || a.b == human || reveal))
            log.push_back("  " + who + " stole 1 " + RES_LABEL[r] + " from " + name(a.b));
          else if (r >= 0)
            log.push_back("  " + who + " stole a card from " + name(a.b));
          else
            log.push_back("  " + name(a.b) + " had nothing to steal");
        }
        break;
      }
      case A_KNIGHT: log.push_back(who + " played a Knight"); break;
      case A_ROADBUILD: log.push_back(who + " played Road Building"); break;
      case A_FREEROAD: log.push_back(who + " built a free road"); break;
      case A_YOP:
        log.push_back(who + " played Year of Plenty: " + RES_LABEL[a.a] + " + " + RES_LABEL[a.b]);
        break;
      case A_MONO: {
        int d[5];
        diff(actor, d);
        log.push_back(who + " played Monopoly on " + RES_LABEL[a.a] + " and collected " + std::to_string(d[a.a]));
        break;
      }
      case A_ROAD: log.push_back(who + " built a road"); break;
      case A_SETTLE: log.push_back(who + " built a settlement"); break;
      case A_CITY: log.push_back(who + " upgraded to a city"); break;
      case A_BUYDEV: {
        if (actor == human || reveal) {
          int t = -1;
          for (int k = 0; k < 5; ++k)
            if (af.pl[actor].devNew[k] > before.pl[actor].devNew[k]) t = k;
          log.push_back(who + " bought a development card" + (t >= 0 ? std::string(" (") + DEV_LABEL[t] + ")" : ""));
        } else {
          log.push_back(who + " bought a development card");
        }
        break;
      }
      case A_MARITIME: {
        int ratio = maritimeRatio(before.pl[actor], a.a);
        log.push_back(who + " traded " + std::to_string(ratio) + " " + RES_LABEL[a.a] + " with the bank for 1 " +
                      RES_LABEL[a.b]);
        break;
      }
      case A_END: log.push_back(who + " ended the turn"); break;
      default: break;
    }
    if (af.longestRoad != before.longestRoad)
      log.push_back(af.longestRoad == NONE ? "Nobody holds Longest Road now"
                                           : name(af.longestRoad) + " took Longest Road");
    if (af.largestArmy != before.largestArmy && af.largestArmy != NONE)
      log.push_back(name(af.largestArmy) + " took Largest Army");
    if (af.phase == PH_OVER && af.winner != NONE)
      log.push_back(name(af.winner) + " won with " + std::to_string(totalVP(af, af.winner)) + " points!");
  }

  // Apply a move and let every bot's card tracker see it.
  void applyAll(const Action& act, int actor) {
    State before = s;
    Action a = act;
    if (a.type == A_ROLL && a.b == 0 && s.balancedDice) a.b = (uint8_t)diceDraw(s, actor, rng);
    apply(s, a, rng);
    for (int i = 0; i < np; ++i)
      if (agents[i]) agents[i]->observe(before, a, s, actor);
  }

  void applyLogged(const Action& a, int actor) {
    State before = s;
    applyAll(a, actor);
    describe(before, a, actor);
  }

  void logTrade(const Action& t, bool ok) {
    int g[5], r[5];
    for (int k = 0; k < 5; ++k) {
      g[k] = t.give[k];
      r[k] = t.get[k];
    }
    std::string who = name(s.cur);
    if (ok)
      log.push_back(who + " traded " + resList(g) + " to " + name(t.c) + " for " + resList(r));
    else
      log.push_back(who + " offered " + name(t.c) + " " + resList(g) + " for " + resList(r) + ": rejected");
  }

  // One bot decision, if a bot is to move. Returns true if something happened.
  bool advance() {
    if (!started || s.phase == PH_OVER || hasOffer) return false;
    int d = decider(s);
    if (d == human) return false;
    if (s.turn > 600) {
      s.phase = PH_OVER;
      log.push_back("Turn limit reached");
      return true;
    }
    Action a = agents[d]->act(s, rng);
    if (a.type == A_TRADE) {
      s.tradesProposed++;
      if (!tradeValid(s, a)) {
        agents[d]->tradeRejected(s, a);
        return true;
      }
      if (a.c == human) {
        hasOffer = true;
        offer = a;
        int g[5], r[5];
        for (int k = 0; k < 5; ++k) {
          g[k] = a.give[k];
          r[k] = a.get[k];
        }
        log.push_back(name(d) + " offers you " + resList(g) + " for your " + resList(r));
        return true;
      }
      bool ok = agents[a.c]->acceptTrade(s, a, a.c, rng);
      logTrade(a, ok);
      if (ok) applyAll(a, d);
      else agents[d]->tradeRejected(s, a);
      return true;
    }
    applyLogged(a, d);
    return true;
  }

  std::string respond(bool accept) {
    if (!hasOffer) return "no offer pending";
    hasOffer = false;
    bool ok = accept && tradeValid(s, offer);
    logTrade(offer, ok);
    if (ok) applyAll(offer, s.cur);
    else agents[s.cur]->tradeRejected(s, offer);
    return "";
  }

  std::string act(const Action& a) {
    if (!started) return "no game";
    if (s.phase == PH_OVER) return "game over";
    if (hasOffer) return "answer the pending offer first";
    if (decider(s) != human) return "not your move";
    if (a.type == A_TRADE) {
      if (s.phase != PH_MAIN || s.cur != human) return "you can only trade on your turn after rolling";
      if (a.c >= np || a.c == human) return "pick a bot to trade with";
      int ng = 0, nr = 0;
      bool overlap = false, lack = false, partnerLacks = false;
      for (int r = 0; r < 5; ++r) {
        ng += a.give[r];
        nr += a.get[r];
        if (a.give[r] && a.get[r]) overlap = true;
        if (a.give[r] > s.pl[human].res[r]) lack = true;
        if (a.get[r] > s.pl[a.c].res[r]) partnerLacks = true;
      }
      bool gifts = s.teamMode && sameTeam(s, human, a.c);
      if (ng == 0 && nr == 0) return "the trade is empty";
      if (!gifts && ng == 0) return "you have to give at least one card (gifts are only allowed between teammates)";
      if (!gifts && nr == 0) return "ask for at least one card (gifts are only allowed between teammates)";
      if (overlap) return "you can't give and get the same resource in one trade";
      if (lack) return "you don't have the cards you're offering";
      if (humanTradeTurn != s.turn) {
        humanTradeTurn = s.turn;
        humanTrades = 0;
      }
      if (++humanTrades > 12) return "too many offers this turn";
      if (partnerLacks) {
        // looks like an ordinary refusal so it doesn't reveal the bot's hand
        logTrade(a, false);
        return "";
      }
      bool ok = agents[a.c]->acceptTrade(s, a, a.c, rng);
      logTrade(a, ok);
      if (ok) applyAll(a, human);
      return "";
    }
    if (a.type == A_DISCARD) {
      if (s.phase != PH_DISCARD) return "nothing to discard";
      int tot = 0;
      for (int r = 0; r < 5; ++r) {
        if (a.give[r] > s.pl[human].res[r]) return "you don't have those cards";
        tot += a.give[r];
      }
      if (tot != s.discardNeed[human]) return "discard exactly " + std::to_string(s.discardNeed[human]) + " cards";
      applyLogged(a, human);
      return "";
    }
    std::vector<Action> legal;
    legalActions(s, legal);
    for (const Action& l : legal) {
      if (l.type != a.type || l.a != a.a || l.b != a.b) continue;
      applyLogged(l, human);
      return "";
    }
    return "illegal move";
  }

  std::string topoJson() const {
    const Topology& t = topo();
    std::ostringstream o;
    o << "{\"hexes\":[";
    for (int h = 0; h < NH; ++h)
      o << (h ? "," : "") << "{\"x\":" << t.hexX[h] << ",\"y\":" << t.hexY[h] << ",\"verts\":" << jarr(t.hexVert[h], 6)
        << "}";
    o << "],\"verts\":[";
    for (int v = 0; v < NV; ++v) o << (v ? "," : "") << "[" << t.vertX[v] << "," << t.vertY[v] << "]";
    o << "],\"edges\":[";
    for (int e = 0; e < NE; ++e) o << (e ? "," : "") << "[" << t.edgeVert[e][0] << "," << t.edgeVert[e][1] << "]";
    o << "],\"ports\":[";
    for (int p = 0; p < NPORTS; ++p)
      o << (p ? "," : "") << "[" << t.edgeVert[t.portEdge[p]][0] << "," << t.edgeVert[t.portEdge[p]][1] << "]";
    o << "]}";
    return o.str();
  }

  std::string stateJson() {
    std::ostringstream o;
    if (!started) return "{\"started\":false}";
    int d = decider(s);
    o << "{\"started\":true,\"players\":" << np << ",\"human\":" << human << ",\"cur\":" << (int)s.cur
      << ",\"decider\":" << d << ",\"phase\":" << jstr(PHASE_NAME[s.phase]) << ",\"turn\":" << s.turn
      << ",\"lastRoll\":" << (int)s.lastRoll << ",\"robber\":" << (int)s.robber
      << ",\"winner\":" << (s.winner == NONE ? -1 : (int)s.winner) << ",\"reveal\":" << (reveal ? "true" : "false");
    o << ",\"hexRes\":" << jarr(s.hexRes, NH) << ",\"hexNum\":" << jarr(s.hexNum, NH)
      << ",\"portType\":" << jarr(s.portType, NPORTS);
    o << ",\"vOwn\":" << jarr(s.vOwn, NV) << ",\"eOwn\":" << jarr(s.eOwn, NE) << ",\"bank\":" << jarr(s.bank, 5)
      << ",\"deck\":" << deckSize(s);
    o << ",\"names\":[";
    for (int p = 0; p < np; ++p) o << (p ? "," : "") << jstr(name(p));
    o << "],\"pl\":[";
    for (int p = 0; p < np; ++p) {
      const Player& P = s.pl[p];
      bool mine = p == human || reveal;
      o << (p ? "," : "") << "{\"cards\":" << handSize(P) << ",\"dev\":" << (int)P.devCount
        << ",\"knights\":" << (int)P.knights << ",\"roadLen\":" << (int)P.roadLen << ",\"vp\":" << publicVP(s, p)
        << ",\"settlements\":" << (int)P.settlements << ",\"cities\":" << (int)P.cities << ",\"roads\":" << (int)P.roads
        << ",\"lr\":" << (s.longestRoad == p ? "true" : "false") << ",\"la\":" << (s.largestArmy == p ? "true" : "false")
        << ",\"ports\":" << (int)P.portMask;
      if (mine) {
        int devAll[5];
        for (int k = 0; k < 5; ++k) devAll[k] = P.dev[k] + P.devNew[k];
        o << ",\"res\":" << jarr(P.res, 5) << ",\"devPlayable\":" << jarr(P.dev, 5) << ",\"devNew\":" << jarr(P.devNew, 5)
          << ",\"devAll\":" << jarr(devAll, 5) << ",\"vpTotal\":" << totalVP(s, p);
      }
      o << "}";
    }
    o << "]";
    // Everyone's winning chances judged from your seat, with lookahead: during a
    // turn the rest of that turn is searched (so a win available now shows up),
    // and before a roll the next turn is averaged over all dice totals.
    float wp[MAXP] = {0, 0, 0, 0};
    if (probPlanner) {
      State v = makeView(s, human);
      Vec val{};
      std::vector<Action> none;
      if (s.phase == PH_OVER) terminalValue(s, val.data());
      else if (s.phase == PH_MAIN || s.phase == PH_ROBBER || s.phase == PH_ROADBUILD)
        val = probPlanner->value(v, human, 300, none);
      else if (s.phase == PH_PREROLL)
        val = probPlanner->nextTurnValue(v, human);
      else if (s.phase == PH_SETUP_SETTLE || s.phase == PH_SETUP_ROAD)
        // everyone takes the best spot left: you (and lookahead bots) by looking ahead,
        // other bots as they actually choose
        val = (decider(s) == human || setupLook > 0)
                  ? probPlanner->setupBestValue(v, human, decider(s) == human ? 12 : setupLook)
                  : probPlanner->setupValue(v, human);
      else
        val = probPlanner->evalAs(v, human);
      for (int p = 0; p < MAXP; ++p) wp[p] = val[p];
    }
    o << ",\"winProb\":[";
    for (int p = 0; p < np; ++p) o << (p ? "," : "") << wp[p];
    o << "]";
    if (hasOffer) {
      o << ",\"offer\":{\"from\":" << (int)s.cur << ",\"give\":" << jarr(offer.give, 5) << ",\"get\":" << jarr(offer.get, 5)
        << "}";
    }
    if (d == human && s.phase != PH_OVER && !hasOffer) {
      if (s.phase == PH_DISCARD) o << ",\"discardNeed\":" << (int)s.discardNeed[human];
      std::vector<Action> legal;
      if (s.phase != PH_DISCARD) legalActions(s, legal);
      o << ",\"legal\":[";
      for (size_t i = 0; i < legal.size(); ++i)
        o << (i ? "," : "") << "{\"t\":" << jstr(ACT_NAME[legal[i].type]) << ",\"type\":" << (int)legal[i].type
          << ",\"a\":" << (int)legal[i].a << ",\"b\":" << (int)legal[i].b << "}";
      o << "]";
      if (s.phase == PH_MAIN) {
        int ratios[5];
        for (int r = 0; r < 5; ++r) ratios[r] = maritimeRatio(s.pl[human], r);
        o << ",\"ratios\":" << jarr(ratios, 5);
      }
    }
    o << ",\"log\":[";
    for (size_t i = 0; i < log.size(); ++i) o << (i ? "," : "") << jstr(log[i]);
    o << "]}";
    log.clear();
    return o.str();
  }
};

int runServe() {
  Session g;
  std::string line;
  std::ios::sync_with_stdio(false);
  while (std::getline(std::cin, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    std::istringstream in(line);
    std::string cmd;
    in >> cmd;
    std::string out;
    if (cmd == "quit") break;
    if (cmd == "new") {
      int players = 3, seat = 0, budget = 400, deep = 0, look = 0, rules = 0;
      unsigned long long seed = 1;
      std::string spec = "heuristic";
      in >> players >> seat >> seed >> spec >> budget >> deep >> look;
      if (!(in >> rules)) rules = 0;  // 1 = the 1v1 variant rules
      std::string err;
      if (players < 2 || players > 4 || seat < 0 || seat >= players)
        out = "{\"error\":\"bad game settings\"}";
      else if (rules == 1 && players != 2)  // its nets were trained for these rules with 2 players only
        out = "{\"error\":\"the 1v1 variant is for 2 players\"}";
      else if (!g.start(players, seat, seed, spec, budget, deep, look, &err, rules))
        out = "{\"error\":" + jstr(err) + "}";
      else
        out = "{\"topo\":" + g.topoJson() + ",\"state\":" + g.stateJson() + "}";
    } else if (cmd == "topo") {
      out = g.started ? "{\"topo\":" + g.topoJson() + ",\"state\":" + g.stateJson() + "}" : "{\"state\":{\"started\":false}}";
    } else if (cmd == "state") {
      out = "{\"state\":" + g.stateJson() + "}";
    } else if (cmd == "advance") {
      bool acted = g.advance();
      out = std::string("{\"acted\":") + (acted ? "true" : "false") + ",\"state\":" + g.stateJson() + "}";
    } else if (cmd == "reveal") {
      int r = 0;
      in >> r;
      g.reveal = r != 0;
      out = "{\"state\":" + g.stateJson() + "}";
    } else if (cmd == "act") {
      Action a;
      int v[14];
      for (int k = 0; k < 14; ++k) {
        v[k] = 0;
        in >> v[k];
      }
      a.type = (uint8_t)v[0];
      a.a = (uint8_t)v[1];
      a.b = (uint8_t)v[2];
      a.c = (uint8_t)v[3];
      for (int k = 0; k < 5; ++k) {
        a.give[k] = (uint8_t)v[4 + k];
        a.get[k] = (uint8_t)v[9 + k];
      }
      std::string err = g.act(a);
      out = "{" + (err.empty() ? std::string() : "\"error\":" + jstr(err) + ",") + "\"state\":" + g.stateJson() + "}";
    } else if (cmd == "respond") {
      int r = 0;
      in >> r;
      std::string err = g.respond(r != 0);
      out = "{" + (err.empty() ? std::string() : "\"error\":" + jstr(err) + ",") + "\"state\":" + g.stateJson() + "}";
    } else {
      out = "{\"error\":\"unknown command\"}";
    }
    std::cout << out << "\n" << std::flush;
  }
  return 0;
}

}  // namespace catanai
