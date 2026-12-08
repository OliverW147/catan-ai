#include "core.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <map>
#include <set>
#include <utility>

namespace catanai {

const char* RES_NAME[6] = {"wood", "brick", "sheep", "wheat", "ore", "desert"};
const char* DEV_NAME[5] = {"knight", "vp", "roadbuild", "yop", "monopoly"};

// ---------------------------------------------------------------- topology

static void rot60(int x, int y, int& ox, int& oy) {
  ox = (x - y) / 2;
  oy = (3 * x + y) / 2;
}

static void applySym(int k, int x, int y, int& ox, int& oy) {
  int r = k % 6;
  for (int i = 0; i < r; ++i) {
    int nx, ny;
    rot60(x, y, nx, ny);
    x = nx;
    y = ny;
  }
  if (k >= 6) x = -x;
  ox = x;
  oy = y;
}

int Topology::edgeBetween(int a, int b) const {
  for (int j = 0; j < vertEdgeN[a]; ++j) {
    int e = vertEdge[a][j];
    if (edgeVert[e][0] == b || edgeVert[e][1] == b) return e;
  }
  return -1;
}

static Topology buildTopology() {
  Topology t;
  memset(&t, 0, sizeof t);
  int h = 0;
  for (int r = -2; r <= 2; ++r)
    for (int q = -2; q <= 2; ++q) {
      if (std::abs(q + r) > 2) continue;
      t.hexX[h] = 2 * q + r;
      t.hexY[h] = 3 * r;
      ++h;
    }
  const int cx[6] = {0, 1, 1, 0, -1, -1}, cy[6] = {-2, -1, 1, 2, 1, -1};
  std::vector<std::pair<int, int>> pts;  // (y, x) so sorting is row-major
  for (int i = 0; i < NH; ++i)
    for (int k = 0; k < 6; ++k) pts.push_back({t.hexY[i] + cy[k], t.hexX[i] + cx[k]});
  std::sort(pts.begin(), pts.end());
  pts.erase(std::unique(pts.begin(), pts.end()), pts.end());
  if ((int)pts.size() != NV) {
    fprintf(stderr, "topology: expected %d vertices, got %d\n", NV, (int)pts.size());
    abort();
  }
  std::map<std::pair<int, int>, int> vid;
  for (int v = 0; v < NV; ++v) {
    t.vertY[v] = pts[v].first;
    t.vertX[v] = pts[v].second;
    vid[pts[v]] = v;
  }
  std::set<std::pair<int, int>> edgeSet;
  for (int i = 0; i < NH; ++i)
    for (int k = 0; k < 6; ++k) {
      int v = vid[{t.hexY[i] + cy[k], t.hexX[i] + cx[k]}];
      t.hexVert[i][k] = v;
      t.vertHex[v][t.vertHexN[v]++] = i;
    }
  for (int i = 0; i < NH; ++i)
    for (int k = 0; k < 6; ++k) {
      int a = t.hexVert[i][k], b = t.hexVert[i][(k + 1) % 6];
      edgeSet.insert({std::min(a, b), std::max(a, b)});
    }
  if ((int)edgeSet.size() != NE) {
    fprintf(stderr, "topology: expected %d edges, got %d\n", NE, (int)edgeSet.size());
    abort();
  }
  int e = 0;
  for (auto& pr : edgeSet) {
    t.edgeVert[e][0] = pr.first;
    t.edgeVert[e][1] = pr.second;
    int a = pr.first, b = pr.second;
    t.vertEdge[a][t.vertEdgeN[a]++] = e;
    t.vertEdge[b][t.vertEdgeN[b]++] = e;
    t.vertVert[a][t.vertVertN[a]++] = b;
    t.vertVert[b][t.vertVertN[b]++] = a;
    ++e;
  }
  for (int i = 0; i < NH; ++i)
    for (int j = 0; j < NH; ++j) {
      int dx = t.hexX[j] - t.hexX[i], dy = t.hexY[j] - t.hexY[i];
      if ((std::abs(dx) == 2 && dy == 0) || (std::abs(dx) == 1 && std::abs(dy) == 3))
        t.hexNbr[i][t.hexNbrN[i]++] = j;
    }
  // coastal edges: belong to exactly one hex
  std::vector<int> edgeHexCount(NE, 0);
  for (int i = 0; i < NH; ++i)
    for (int k = 0; k < 6; ++k) {
      int a = t.hexVert[i][k], b = t.hexVert[i][(k + 1) % 6];
      edgeHexCount[t.edgeBetween(a, b)]++;
    }
  std::vector<std::pair<double, int>> coast;
  for (int i = 0; i < NE; ++i)
    if (edgeHexCount[i] == 1) {
      int a = t.edgeVert[i][0], b = t.edgeVert[i][1];
      double u = (t.vertX[a] + t.vertX[b]) * std::sqrt(3.0) / 2, w = (t.vertY[a] + t.vertY[b]) / 2.0;
      coast.push_back({std::atan2(w, u), i});
    }
  std::sort(coast.begin(), coast.end());
  // the official harbour frame (the same nine edges as Catanatron's map): three of the nine sit on a
  // corner hex's outer edge, where both corners touch only that hex
  const int portIdx[NPORTS] = {1, 4, 7, 11, 14, 17, 21, 24, 27};
  for (int v = 0; v < NV; ++v) t.vertPort[v] = -1;
  for (int p = 0; p < NPORTS; ++p) {
    int ed = coast[portIdx[p] % coast.size()].second;
    t.portEdge[p] = ed;
    t.vertPort[t.edgeVert[ed][0]] = p;
    t.vertPort[t.edgeVert[ed][1]] = p;
  }
  // symmetries
  std::map<std::pair<int, int>, int> hid;
  for (int i = 0; i < NH; ++i) hid[{t.hexX[i], t.hexY[i]}] = i;
  std::map<std::pair<int, int>, int> vxy;
  for (int v = 0; v < NV; ++v) vxy[{t.vertX[v], t.vertY[v]}] = v;
  for (int k = 0; k < 12; ++k) {
    for (int i = 0; i < NH; ++i) {
      int ox, oy;
      applySym(k, t.hexX[i], t.hexY[i], ox, oy);
      t.symHex[k][i] = hid.at({ox, oy});
    }
    for (int v = 0; v < NV; ++v) {
      int ox, oy;
      applySym(k, t.vertX[v], t.vertY[v], ox, oy);
      t.symVert[k][v] = vxy.at({ox, oy});
    }
    for (int i = 0; i < NE; ++i) {
      int a = t.symVert[k][t.edgeVert[i][0]], b = t.symVert[k][t.edgeVert[i][1]];
      t.symEdge[k][i] = t.edgeBetween(a, b);
    }
  }
  return t;
}

static Topology& mutableTopo() {
  static Topology t = buildTopology();
  return t;
}

const Topology& topo() { return mutableTopo(); }

void setPortEdges(const int edges[NPORTS]) {
  Topology& t = mutableTopo();
  ++t.portGen;
  for (int v = 0; v < NV; ++v) t.vertPort[v] = -1;
  for (int p = 0; p < NPORTS; ++p) {
    t.portEdge[p] = edges[p];
    t.vertPort[t.edgeVert[edges[p]][0]] = p;
    t.vertPort[t.edgeVert[edges[p]][1]] = p;
  }
}

// ---------------------------------------------------------------- setup

template <typename T>
static void shuffleArr(T* a, int n, Rng& rng) {
  for (int i = n - 1; i > 0; --i) std::swap(a[i], a[rng.below(i + 1)]);
}

int BalancedDice::draw(int player, Rng& rng) {
  thrown |= 1u << player;
  if (cards < 13) reshuffle();
  double w[13] = {}, tot = 0.0;
  for (int t = 2; t <= 12; ++t) w[t] = (double)left[t] / cards * std::max(0.0, 1.0 - 0.34 * recentCount[t]);
  int n = 0;
  for (unsigned m = thrown; m; m &= m - 1) ++n;
  double imbalance = 1.0;
  if (totalSevens >= n && n > 0) {
    double ideal = 1.0 / n, share = (double)sevens[player] / totalSevens;
    imbalance = 1.0 + (ideal - share) / ideal;
  }
  double streak = streakCount ? 0.4 * streakCount * (streakHolder == player ? -1.0 : 1.0) : 0.0;
  w[7] *= std::min(2.0, std::max(0.0, imbalance + streak));
  for (int t = 2; t <= 12; ++t) tot += w[t];
  int total = 7;
  if (tot > 0) {
    double r = rng.uniform() * tot;
    for (int t = 2; t <= 12; ++t) {
      if (w[t] <= 0) continue;
      total = t;
      if (r < w[t]) break;
      r -= w[t];
    }
  }
  if (left[total] > 0) { --left[total]; --cards; }
  if (nRecent == 5) {
    --recentCount[recent[0]];
    for (int i = 1; i < 5; ++i) recent[i - 1] = recent[i];
    --nRecent;
  }
  recent[nRecent++] = total;
  ++recentCount[total];
  if (total == 7) {
    ++sevens[player];
    ++totalSevens;
    if (streakHolder == player) ++streakCount;
    else { streakHolder = player; streakCount = 1; }
  }
  return total;
}

// The 12 ways to lay the official number spiral: from one of the 6 corner hexes, either way round
// the outer ring, then the inner ring from the hex next to that corner, then the centre.
static const std::vector<std::vector<int>>& spiralOrders() {
  static const std::vector<std::vector<int>> orders = [] {
    const Topology& t = topo();
    std::vector<std::pair<double, int>> ring[3];
    for (int h = 0; h < NH; ++h) {
      int r = t.hexY[h] / 3, q = (t.hexX[h] - r) / 2;
      int d = std::max({std::abs(q), std::abs(r), std::abs(q + r)});
      ring[d].push_back({std::atan2(t.hexY[h] / 2.0, t.hexX[h] * std::sqrt(3.0) / 2), h});
    }
    for (auto& rg : ring) std::sort(rg.begin(), rg.end());
    std::vector<std::vector<int>> out;
    for (int c = 0; c < 12; ++c) {
      int h0 = ring[2][c].second, r = t.hexY[h0] / 3, q = (t.hexX[h0] - r) / 2;
      if (q != 0 && r != 0 && q + r != 0) continue;  // not a corner hex
      int i0 = 0;
      for (int j = 1; j < 6; ++j) {
        auto gap = [&](int k) { return std::abs(std::remainder(ring[1][k].first - ring[2][c].first, 6.283185307179586)); };
        if (gap(j) < gap(i0)) i0 = j;
      }
      for (int dir = -1; dir <= 1; dir += 2) {
        std::vector<int> o;
        for (int i = 0; i < 12; ++i) o.push_back(ring[2][((c + dir * i) % 12 + 12) % 12].second);
        for (int i = 0; i < 6; ++i) o.push_back(ring[1][((i0 + dir * i) % 6 + 6) % 6].second);
        o.push_back(ring[0][0].second);
        out.push_back(o);
      }
    }
    return out;
  }();
  return orders;
}

static const int DICE_WAYS[13] = {0, 0, 1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1};

void diceFresh(DiceDeck& d) {
  memset(&d, 0, sizeof d);
  for (int t = 2; t <= 12; ++t) d.left[t - 2] = (uint8_t)DICE_WAYS[t];
  d.cards = 36;
  d.streakHolder = NONE;
}

// the weights BalancedDice::draw uses, normalised (the same arithmetic, so draws match it exactly)
static double diceWeights(const State& s, int roller, double w[13]) {
  const DiceDeck& d = s.dice;
  int left[13] = {}, cards = d.cards;
  for (int t = 2; t <= 12; ++t) left[t] = d.left[t - 2];
  if (cards < 13) {
    for (int t = 2; t <= 12; ++t) left[t] = DICE_WAYS[t];
    cards = 36;
  }
  int recentCount[13] = {};
  for (int i = 0; i < d.nRecent; ++i) recentCount[d.recent[i]]++;
  double tot = 0.0;
  w[0] = w[1] = 0.0;
  for (int t = 2; t <= 12; ++t) w[t] = (double)left[t] / cards * std::max(0.0, 1.0 - 0.34 * recentCount[t]);
  unsigned thrown = d.thrown | (1u << roller);
  int n = 0, totalSevens = 0;
  for (unsigned m = thrown; m; m &= m - 1) ++n;
  for (int i = 0; i < MAXP; ++i) totalSevens += d.sevens[i];
  double imbalance = 1.0;
  if (totalSevens >= n && n > 0) {
    double ideal = 1.0 / n, share = (double)d.sevens[roller] / totalSevens;
    imbalance = 1.0 + (ideal - share) / ideal;
  }
  double streak = d.streakCount ? 0.4 * d.streakCount * (d.streakHolder == roller ? -1.0 : 1.0) : 0.0;
  w[7] *= std::min(2.0, std::max(0.0, imbalance + streak));
  for (int t = 2; t <= 12; ++t) tot += w[t];
  return tot;
}

void diceOdds(const State& s, int roller, double p[13]) {
  double tot = diceWeights(s, roller, p);
  for (int t = 0; t < 13; ++t) p[t] = tot > 0 ? p[t] / tot : (t == 7 ? 1.0 : 0.0);
}

int diceDraw(const State& s, int roller, Rng& rng) {
  double w[13];
  double tot = diceWeights(s, roller, w);
  int total = 7;
  if (tot > 0) {
    double r = rng.uniform() * tot;
    for (int t = 2; t <= 12; ++t) {
      if (w[t] <= 0) continue;
      total = t;
      if (r < w[t]) break;
      r -= w[t];
    }
  }
  return total;
}

void diceRecord(State& s, int roller, int total) {
  DiceDeck& d = s.dice;
  d.thrown |= (uint8_t)(1u << roller);
  if (d.cards < 13) {
    for (int t = 2; t <= 12; ++t) d.left[t - 2] = (uint8_t)DICE_WAYS[t];
    d.cards = 36;
  }
  if (total < 2 || total > 12) return;
  if (d.left[total - 2] > 0) {
    --d.left[total - 2];
    --d.cards;
  }
  if (d.nRecent == 5) {
    for (int i = 1; i < 5; ++i) d.recent[i - 1] = d.recent[i];
    --d.nRecent;
  }
  d.recent[d.nRecent++] = (uint8_t)total;
  if (total == 7) {
    if (d.sevens[roller] < 255) ++d.sevens[roller];
    if (d.streakHolder == roller) {
      if (d.streakCount < 255) ++d.streakCount;
    } else {
      d.streakHolder = (uint8_t)roller;
      d.streakCount = 1;
    }
  }
}

void newGame(State& s, const GameOptions& opt, Rng& rng) {
  memset(&s, 0, sizeof s);
  const Topology& t = topo();
  uint8_t tiles[NH] = {WOOD,  WOOD,  WOOD,  WOOD, BRICK, BRICK, BRICK, SHEEP, SHEEP, SHEEP,
                       SHEEP, WHEAT, WHEAT, WHEAT, WHEAT, ORE,  ORE,   ORE,   DESERT};
  uint8_t nums[18] = {2, 3, 3, 4, 4, 5, 5, 6, 6, 8, 8, 9, 9, 10, 10, 11, 11, 12};
  if (opt.spiralNumbers) {
    // the rulebook's set-up lays tokens A-R along the spiral, skipping the desert
    static const uint8_t SPIRAL[18] = {5, 2, 6, 3, 8, 10, 9, 12, 11, 4, 8, 10, 9, 4, 5, 6, 3, 11};
    const auto& orders = spiralOrders();
    shuffleArr(tiles, NH, rng);
    const std::vector<int>& order = orders[rng.below((int)orders.size())];
    int k = 0;
    for (int h : order) {
      s.hexRes[h] = tiles[h];
      s.hexNum[h] = tiles[h] == DESERT ? 0 : SPIRAL[k++];
    }
  } else {
    for (int attempt = 0;; ++attempt) {
      shuffleArr(tiles, NH, rng);
      shuffleArr(nums, 18, rng);
      int k = 0;
      for (int h = 0; h < NH; ++h) {
        s.hexRes[h] = tiles[h];
        s.hexNum[h] = tiles[h] == DESERT ? 0 : nums[k++];
      }
      if (!opt.no68Adjacent) break;
      bool bad = false;
      for (int h = 0; h < NH && !bad; ++h) {
        if (s.hexNum[h] != 6 && s.hexNum[h] != 8) continue;
        for (int j = 0; j < t.hexNbrN[h]; ++j) {
          int n = s.hexNum[t.hexNbr[h][j]];
          if (n == 6 || n == 8) bad = true;
        }
      }
      if (!bad || attempt > 1000) break;
    }
  }
  uint8_t ports[NPORTS] = {WOOD, BRICK, SHEEP, WHEAT, ORE, PORT_GENERIC, PORT_GENERIC, PORT_GENERIC, PORT_GENERIC};
  shuffleArr(ports, NPORTS, rng);
  memcpy(s.portType, ports, NPORTS);
  for (int h = 0; h < NH; ++h)
    if (s.hexRes[h] == DESERT) s.robber = (uint8_t)h;
  for (int r = 0; r < 5; ++r) s.bank[r] = 19;
  s.numPlayers = (uint8_t)opt.numPlayers;
  s.teamMode = opt.teams ? 1 : 0;
  for (int i = 0; i < MAXP; ++i) s.team[i] = (uint8_t)(opt.teams ? (i % 2) : i);
  s.vpToWin = (uint8_t)opt.vpToWin;
  s.discardLimit = (uint8_t)opt.discardLimit;
  s.friendlyRobber = opt.friendlyRobber ? 1 : 0;
  s.balancedDice = opt.balancedDice ? 1 : 0;
  diceFresh(s.dice);
  s.largestArmy = s.longestRoad = s.winner = NONE;
  s.lastSetupVert = NONE;
  s.phase = PH_SETUP_SETTLE;
  s.cur = 0;
  s.turn = 0;
}

// ---------------------------------------------------------------- queries

int decider(const State& s) {
  if (s.phase == PH_DISCARD) {
    for (int i = 0; i < s.numPlayers; ++i)
      if (s.discardMask & (1 << i)) return i;
  }
  return s.cur;
}

int publicVP(const State& s, int p) {
  const Player& P = s.pl[p];
  int vp = P.settlements + 2 * P.cities;
  if (s.longestRoad == p) vp += 2;
  if (s.largestArmy == p) vp += 2;
  return vp;
}

int totalVP(const State& s, int p) {
  return publicVP(s, p) + s.pl[p].dev[VPCARD] + s.pl[p].devNew[VPCARD];
}

bool settleSpotFree(const State& s, int v) {
  if (s.vOwn[v]) return false;
  const Topology& t = topo();
  for (int j = 0; j < t.vertVertN[v]; ++j)
    if (s.vOwn[t.vertVert[v][j]]) return false;
  return true;
}

bool roadLegal(const State& s, int p, int e) {
  if (s.eOwn[e]) return false;
  const Topology& t = topo();
  for (int k = 0; k < 2; ++k) {
    int v = t.edgeVert[e][k];
    int o = owner(s, v);
    if (o == p) return true;
    if (o >= 0) continue;  // an opponent's building blocks connection through v
    for (int j = 0; j < t.vertEdgeN[v]; ++j) {
      int e2 = t.vertEdge[v][j];
      if (e2 != e && s.eOwn[e2] == p + 1) return true;
    }
  }
  return false;
}

bool settleLegal(const State& s, int p, int v) {
  if (!settleSpotFree(s, v)) return false;
  const Topology& t = topo();
  for (int j = 0; j < t.vertEdgeN[v]; ++j)
    if (s.eOwn[t.vertEdge[v][j]] == p + 1) return true;
  return false;
}

bool anyRoadLegal(const State& s, int p) {
  for (int e = 0; e < NE; ++e)
    if (roadLegal(s, p, e)) return true;
  return false;
}

int deckSize(const State& s) {
  int n = DEV_TOTAL;
  for (int t = 0; t < 5; ++t) n -= s.devPlayed[t];
  for (int i = 0; i < s.numPlayers; ++i) n -= s.pl[i].devCount;
  return n;
}

void unseenDev(const State& s, int persp, int out[5]) {
  for (int t = 0; t < 5; ++t) {
    int n = DEV_INIT[t] - s.devPlayed[t];
    for (int i = 0; i < s.numPlayers; ++i)
      if (i == persp || (s.teamMode && sameTeam(s, i, persp))) n -= s.pl[i].dev[t] + s.pl[i].devNew[t];
    out[t] = n < 0 ? 0 : n;
  }
}

void drawDistribution(const State& s, int out[5]) {
  for (int t = 0; t < 5; ++t) {
    int n = DEV_INIT[t] - s.devPlayed[t];
    for (int i = 0; i < s.numPlayers; ++i) n -= s.pl[i].dev[t] + s.pl[i].devNew[t];
    out[t] = n < 0 ? 0 : n;
  }
}

// ---------------------------------------------------------------- longest road

int computeRoadLen(const State& s, int p) {
  const Topology& t = topo();
  int edges[MAX_ROADS + 1];
  int n = 0;
  for (int e = 0; e < NE && n < MAX_ROADS; ++e)
    if (s.eOwn[e] == p + 1) edges[n++] = e;
  if (n == 0) return 0;
  // local graph
  int8_t vl[NV][3];
  uint8_t vn[NV];
  memset(vn, 0, sizeof vn);
  for (int i = 0; i < n; ++i)
    for (int k = 0; k < 2; ++k) {
      int v = t.edgeVert[edges[i]][k];
      vl[v][vn[v]++] = (int8_t)i;
    }
  bool blocked[NV];
  for (int v = 0; v < NV; ++v) {
    int o = owner(s, v);
    blocked[v] = (o >= 0 && o != p);
  }
  int best = 0;
  // iterative DFS with explicit stack
  struct Frame {
    int v;
    uint16_t mask;
    int len;
  };
  Frame stack[64 * 4];
  // A longest road can always start at a road end, a fork or a blocked corner: one starting at an
  // unblocked corner with two roads either extends backwards or is a closed loop, which can start
  // anywhere on it. So only those corners are tried, plus one corner of any pure loop (a component
  // none of whose corners qualifies; its corners are the only ones the first pass never reaches).
  bool reached[NV] = {};
  for (int pass = 0; pass < 2 && best < n; ++pass)
  for (int start = 0; start < NV; ++start) {
    if (!vn[start]) continue;
    if (pass == 0 ? (vn[start] == 2 && !blocked[start]) : reached[start]) continue;
    int sp = 0;
    stack[sp++] = {start, 0, 0};
    while (sp) {
      Frame f = stack[--sp];
      reached[f.v] = true;
      if (f.len > best) best = f.len;
      if (f.len > 0 && blocked[f.v]) continue;
      for (int j = 0; j < vn[f.v]; ++j) {
        int li = vl[f.v][j];
        if (f.mask & (1u << li)) continue;
        int e = edges[li];
        int w = t.edgeVert[e][0] == f.v ? t.edgeVert[e][1] : t.edgeVert[e][0];
        if (sp < (int)(sizeof stack / sizeof stack[0])) stack[sp++] = {w, (uint16_t)(f.mask | (1u << li)), f.len + 1};
      }
    }
    if (best == n) break;
  }
  return best;
}

RoadPotential roadPotential(const State& s, int p) {
  const Topology& t = topo();
  RoadPotential rp;
  const int len0 = s.pl[p].roadLen;
  rp.plus1 = rp.plus2 = len0;
  if (s.pl[p].roads >= MAX_ROADS) return rp;
  int edges[MAX_ROADS + 1], n = 0;
  for (int e = 0; e < NE && n < MAX_ROADS; ++e)
    if (s.eOwn[e] == p + 1) edges[n++] = e;
  int8_t vl[NV][3];
  uint8_t vn[NV] = {};
  for (int i = 0; i < n; ++i)
    for (int k = 0; k < 2; ++k) {
      int v = t.edgeVert[edges[i]][k];
      vl[v][vn[v]++] = (int8_t)i;
    }
  bool blocked[NV];
  for (int v = 0; v < NV; ++v) {
    int o = owner(s, v);
    blocked[v] = o >= 0 && o != p;
  }
  // reach[v]: the longest trail of p's roads ending at v (not passing through a blocked corner)
  int reach[NV] = {};
  struct Frame {
    int v;
    uint16_t mask;
    int len;
  };
  Frame stack[256];
  // as in computeRoadLen: trails start at road ends, forks and blocked corners (then any loop left)
  bool seen[NV] = {};
  for (int pass = 0; pass < 2; ++pass)
  for (int start = 0; start < NV; ++start) {
    if (!vn[start]) continue;
    if (pass == 0 ? (vn[start] == 2 && !blocked[start]) : seen[start]) continue;
    int sp = 0;
    stack[sp++] = {start, 0, 0};
    while (sp) {
      Frame f = stack[--sp];
      seen[f.v] = true;
      reach[f.v] = std::max(reach[f.v], f.len);
      if (f.len > 0 && blocked[f.v]) continue;
      for (int j = 0; j < vn[f.v]; ++j) {
        int li = vl[f.v][j];
        if (f.mask & (1u << li)) continue;
        int e = edges[li];
        int w = t.edgeVert[e][0] == f.v ? t.edgeVert[e][1] : t.edgeVert[e][0];
        if (sp < 256) stack[sp++] = {w, (uint16_t)(f.mask | (1u << li)), f.len + 1};
      }
    }
  }
  // road pieces (components of p's roads), to tell joining two pieces from closing a loop
  int comp[NV];
  for (int v = 0; v < NV; ++v) comp[v] = vn[v] ? v : -1;
  for (bool changed = true; changed;) {
    changed = false;
    for (int i = 0; i < n; ++i) {
      int a = t.edgeVert[edges[i]][0], b = t.edgeVert[edges[i]][1];
      if (blocked[a] || blocked[b]) continue;  // a blocked corner splits the road
      int m = std::min(comp[a], comp[b]);
      if (comp[a] != m || comp[b] != m) comp[a] = comp[b] = m, changed = true;
    }
  }
  auto anchor = [&](int v) { return !blocked[v] && (vn[v] || owner(s, v) == p); };
  // the far end of a new road: what it adds there (another piece of road joined on), if anything
  auto joinAt = [&](int v, int from) { return (!blocked[v] && vn[v] && (comp[v] != comp[from] || comp[from] < 0)) ? reach[v] : 0; };
  for (int e = 0; e < NE; ++e) {
    if (s.eOwn[e]) continue;
    int bestOne = 0;
    for (int k = 0; k < 2; ++k) {
      const int a = t.edgeVert[e][k], m = t.edgeVert[e][1 - k];
      if (!anchor(a)) continue;
      const int one = reach[a] + 1 + joinAt(m, a);
      bestOne = std::max(bestOne, one);
      rp.plus1 = std::max(rp.plus1, one);
      if (blocked[m]) continue;  // a road can end at an opponent's building but not pass it
      for (int j = 0; j < t.vertEdgeN[m]; ++j) {
        const int e2 = t.vertEdge[m][j];
        if (e2 == e || s.eOwn[e2]) continue;
        const int b = t.edgeVert[e2][0] == m ? t.edgeVert[e2][1] : t.edgeVert[e2][0];
        rp.plus2 = std::max(rp.plus2, reach[a] + 2 + joinAt(b, a));
      }
    }
    if (bestOne > len0) ++rp.extend;
  }
  rp.plus2 = std::max(rp.plus2, rp.plus1);
  return rp;
}

static void updateLongestRoad(State& s) {
  int h = s.longestRoad;
  int np = s.numPlayers;
  if (h != NONE && s.pl[h].roadLen >= 5) {
    bool keep = true;
    for (int i = 0; i < np; ++i)
      if (i != h && s.pl[i].roadLen > s.pl[h].roadLen) keep = false;
    if (keep) return;
  }
  int m = 0, cnt = 0, who = NONE;
  for (int i = 0; i < np; ++i) {
    if (s.pl[i].roadLen > m) {
      m = s.pl[i].roadLen;
      cnt = 1;
      who = i;
    } else if (s.pl[i].roadLen == m) {
      ++cnt;
    }
  }
  s.longestRoad = (m >= 5 && cnt == 1) ? (uint8_t)who : NONE;
}

static void updateLargestArmy(State& s, int p) {
  int k = s.pl[p].knights;
  if (k < 3) return;
  if (s.largestArmy == NONE || (s.largestArmy != p && k > s.pl[s.largestArmy].knights)) s.largestArmy = (uint8_t)p;
}

static void checkWin(State& s) {
  if (s.phase == PH_OVER) return;
  if (totalVP(s, s.cur) >= s.vpToWin) {
    s.winner = s.cur;
    s.phase = PH_OVER;
  }
}

// ---------------------------------------------------------------- actions

static inline Action mk(uint8_t type, uint8_t a = 0, uint8_t b = 0, uint8_t c = NONE) {
  Action x;
  x.type = type;
  x.a = a;
  x.b = b;
  x.c = c;
  return x;
}

static void addDevPlays(const State& s, std::vector<Action>& out) {
  const Player& P = s.pl[s.cur];
  if (s.devPlayedThisTurn) return;
  if (P.dev[KNIGHT]) out.push_back(mk(A_KNIGHT));
  if (P.dev[ROADBUILD] && P.roads < MAX_ROADS && anyRoadLegal(s, s.cur)) out.push_back(mk(A_ROADBUILD));
  if (P.dev[YOP]) {
    for (int a = 0; a < 5; ++a)
      for (int b = a; b < 5; ++b) {
        if (a == b ? s.bank[a] >= 2 : (s.bank[a] >= 1 && s.bank[b] >= 1)) out.push_back(mk(A_YOP, a, b));
      }
  }
  if (P.dev[MONO])
    for (int r = 0; r < 5; ++r) out.push_back(mk(A_MONO, r));
}

void enumDiscards(const State& s, int p, std::vector<Action>& out, int limit) {
  const Player& P = s.pl[p];
  int need = s.discardNeed[p];
  Action a = mk(A_DISCARD);
  // recursive enumeration over resource types
  struct Rec {
    static void go(const Player& P, int r, int left, Action& a, std::vector<Action>& out, int limit) {
      if ((int)out.size() >= limit) return;
      if (r == 4) {
        if (left <= P.res[4]) {
          a.give[4] = (uint8_t)left;
          out.push_back(a);
        }
        return;
      }
      int rest = 0;
      for (int k = r + 1; k < 5; ++k) rest += P.res[k];
      int lo = std::max(0, left - rest), hi = std::min<int>(left, P.res[r]);
      for (int x = lo; x <= hi; ++x) {
        a.give[r] = (uint8_t)x;
        go(P, r + 1, left - x, a, out, limit);
      }
      a.give[r] = 0;
    }
  };
  Rec::go(P, 0, need, a, out, limit);
}

void legalActions(const State& s, std::vector<Action>& out) {
  out.clear();
  const Topology& t = topo();
  int p = s.cur;
  const Player& P = s.pl[p];
  switch (s.phase) {
    case PH_SETUP_SETTLE:
      for (int v = 0; v < NV; ++v)
        if (settleSpotFree(s, v)) out.push_back(mk(A_SETUP_SETTLE, v));
      break;
    case PH_SETUP_ROAD: {
      int v = s.lastSetupVert;
      for (int j = 0; j < t.vertEdgeN[v]; ++j) {
        int e = t.vertEdge[v][j];
        if (!s.eOwn[e]) out.push_back(mk(A_SETUP_ROAD, e));
      }
      break;
    }
    case PH_PREROLL:
      out.push_back(mk(A_ROLL));
      addDevPlays(s, out);
      break;
    case PH_DISCARD:
      enumDiscards(s, decider(s), out);
      break;
    case PH_ROBBER: {
      // friendly robber: no hex next to any player showing 2 points or
      // fewer, the one moving the robber included (if that rules out every hex, it is waived)
      auto shielded = [&](int h) {
        if (!s.friendlyRobber) return false;
        for (int k = 0; k < 6; ++k) {
          int o = owner(s, t.hexVert[h][k]);
          if (o >= 0 && publicVP(s, o) <= 2) return true;
        }
        return false;
      };
      size_t first = out.size();
      for (int pass = 0; pass < 2 && out.size() == first; ++pass)
      for (int h = 0; h < NH; ++h) {
        if (h == s.robber || (pass == 0 && shielded(h))) continue;
        bool any = false;
        uint8_t seen = 0;
        for (int k = 0; k < 6; ++k) {
          int o = owner(s, t.hexVert[h][k]);
          if (o < 0 || o == p || (seen & (1 << o))) continue;
          seen |= (uint8_t)(1 << o);
          if (handSize(s.pl[o]) > 0) {
            out.push_back(mk(A_ROBBER, h, o));
            any = true;
          }
        }
        if (!any) out.push_back(mk(A_ROBBER, h, NONE));
      }
      break;
    }
    case PH_MAIN: {
      if (P.roads < MAX_ROADS && canAfford(P, COST_ROAD))
        for (int e = 0; e < NE; ++e)
          if (roadLegal(s, p, e)) out.push_back(mk(A_ROAD, e));
      if (P.settlements < MAX_SETTLE && canAfford(P, COST_SETTLE))
        for (int v = 0; v < NV; ++v)
          if (settleLegal(s, p, v)) out.push_back(mk(A_SETTLE, v));
      if (P.cities < MAX_CITY && canAfford(P, COST_CITY))
        for (int v = 0; v < NV; ++v)
          if (owner(s, v) == p && !isCity(s, v)) out.push_back(mk(A_CITY, v));
      if (canAfford(P, COST_DEV) && deckSize(s) > 0) out.push_back(mk(A_BUYDEV));
      addDevPlays(s, out);
      for (int r = 0; r < 5; ++r) {
        int ratio = maritimeRatio(P, r);
        if (P.res[r] < ratio) continue;
        for (int g = 0; g < 5; ++g)
          if (g != r && s.bank[g] > 0) out.push_back(mk(A_MARITIME, r, g));
      }
      out.push_back(mk(A_END));
      break;
    }
    case PH_ROADBUILD:
      for (int e = 0; e < NE; ++e)
        if (roadLegal(s, p, e)) out.push_back(mk(A_FREEROAD, e));
      break;
    default:
      break;
  }
}

bool tradeValid(const State& s, const Action& a) {
  if (a.type != A_TRADE || s.phase != PH_MAIN) return false;
  int p = s.cur, q = a.c;
  if (q >= s.numPlayers || q == p) return false;
  int ng = 0, nr = 0;
  for (int r = 0; r < 5; ++r) {
    if (a.give[r] > s.pl[p].res[r] || a.get[r] > s.pl[q].res[r]) return false;
    if (a.give[r] && a.get[r]) return false;  // no trading like for like
    ng += a.give[r];
    nr += a.get[r];
  }
  if (ng == 0 && nr == 0) return false;
  bool gifts = s.teamMode && sameTeam(s, p, q);
  if (!gifts && (ng == 0 || nr == 0)) return false;
  return true;
}

static void placeSettlementAt(State& s, int p, int v) {
  const Topology& t = topo();
  s.vOwn[v] = (uint8_t)(p + 1);
  s.pl[p].settlements++;
  int port = t.vertPort[v];
  if (port >= 0) {
    int ty = s.portType[port];
    s.pl[p].portMask |= (uint8_t)(1 << ty);
  }
  // this may break opponents' roads
  bool changed = false;
  for (int j = 0; j < t.vertEdgeN[v]; ++j) {
    int o = s.eOwn[t.vertEdge[v][j]] - 1;
    if (o >= 0 && o != p) {
      int len = computeRoadLen(s, o);
      if (len != s.pl[o].roadLen) {
        s.pl[o].roadLen = (uint8_t)len;
        changed = true;
      }
    }
  }
  if (changed) updateLongestRoad(s);
}

static void placeRoadAt(State& s, int p, int e) {
  s.eOwn[e] = (uint8_t)(p + 1);
  s.pl[p].roads++;
  int len = computeRoadLen(s, p);
  if (len != s.pl[p].roadLen) {
    s.pl[p].roadLen = (uint8_t)len;
    updateLongestRoad(s);
  }
}

static inline void pay(State& s, int p, const uint8_t* cost) {
  for (int r = 0; r < 5; ++r) {
    s.pl[p].res[r] -= cost[r];
    s.bank[r] += cost[r];
  }
}

static void produce(State& s, int roll) {
  const Topology& t = topo();
  int owed[MAXP][5];
  memset(owed, 0, sizeof owed);
  for (int h = 0; h < NH; ++h) {
    if (s.hexNum[h] != roll || h == s.robber) continue;
    int r = s.hexRes[h];
    for (int k = 0; k < 6; ++k) {
      int v = t.hexVert[h][k];
      int o = owner(s, v);
      if (o >= 0) owed[o][r] += isCity(s, v) ? 2 : 1;
    }
  }
  for (int r = 0; r < 5; ++r) {
    int total = 0, cnt = 0, who = -1;
    for (int i = 0; i < s.numPlayers; ++i)
      if (owed[i][r]) {
        total += owed[i][r];
        ++cnt;
        who = i;
      }
    if (!total) continue;
    if (total <= s.bank[r]) {
      for (int i = 0; i < s.numPlayers; ++i) s.pl[i].res[r] += (uint8_t)owed[i][r];
      s.bank[r] -= (uint8_t)total;
    } else if (cnt == 1) {
      int g = std::min<int>(owed[who][r], s.bank[r]);
      s.pl[who].res[r] += (uint8_t)g;
      s.bank[r] -= (uint8_t)g;
    }
  }
}

static void endTurn(State& s) {
  Player& P = s.pl[s.cur];
  for (int t = 0; t < 5; ++t) {
    P.dev[t] += P.devNew[t];
    P.devNew[t] = 0;
  }
  s.devPlayedThisTurn = 0;
  s.tradesProposed = 0;
  s.freeRoads = 0;
  s.cur = (uint8_t)((s.cur + 1) % s.numPlayers);
  s.turn++;
  s.phase = PH_PREROLL;
  checkWin(s);  // a player can reach 10 on someone else's turn; they win at the start of theirs
}

void forceEndTurn(State& s) {
  if (s.phase == PH_OVER) return;
  endTurn(s);
}

void apply(State& s, const Action& a, Rng& rng) {
  const Topology& t = topo();
  int p = s.cur;
  Player& P = s.pl[p];
  switch (a.type) {
    case A_SETUP_SETTLE: {
      placeSettlementAt(s, p, a.a);
      s.lastSetupVert = a.a;
      if (s.setupStep >= s.numPlayers) {
        for (int j = 0; j < t.vertHexN[a.a]; ++j) {
          int h = t.vertHex[a.a][j];
          int r = s.hexRes[h];
          if (r != DESERT && s.bank[r] > 0) {
            P.res[r]++;
            s.bank[r]--;
          }
        }
      }
      s.phase = PH_SETUP_ROAD;
      break;
    }
    case A_SETUP_ROAD: {
      placeRoadAt(s, p, a.a);
      s.setupStep++;
      int n = s.numPlayers;
      if (s.setupStep >= 2 * n) {
        s.cur = 0;
        s.turn = 1;
        s.phase = PH_PREROLL;
      } else {
        int k = s.setupStep;
        s.cur = (uint8_t)(k < n ? k : 2 * n - 1 - k);
        s.phase = PH_SETUP_SETTLE;
      }
      s.lastSetupVert = NONE;
      break;
    }
    case A_ROLL: {
      int total = a.b ? a.b : s.balancedDice ? diceDraw(s, s.cur, rng) : (int)(rng.below(6) + rng.below(6) + 2);
      if (s.balancedDice) diceRecord(s, s.cur, total);
      s.lastRoll = (uint8_t)total;
      if (total == 7) {
        s.discardMask = 0;
        for (int i = 0; i < s.numPlayers; ++i) {
          int hs = handSize(s.pl[i]);
          s.discardNeed[i] = hs > discardLimitOf(s) ? (uint8_t)(hs / 2) : 0;
          if (hs > discardLimitOf(s)) s.discardMask |= (uint8_t)(1 << i);
        }
        s.returnPhase = PH_MAIN;
        s.phase = s.discardMask ? PH_DISCARD : PH_ROBBER;
      } else {
        produce(s, total);
        s.phase = PH_MAIN;
      }
      break;
    }
    case A_DISCARD: {
      int q = decider(s);
      for (int r = 0; r < 5; ++r) {
        s.pl[q].res[r] -= a.give[r];
        s.bank[r] += a.give[r];
      }
      s.discardNeed[q] = 0;
      s.discardMask &= (uint8_t)~(1 << q);
      if (!s.discardMask) s.phase = PH_ROBBER;
      break;
    }
    case A_ROBBER: {
      s.robber = a.a;
      if (a.b != NONE) {
        Player& V = s.pl[a.b];
        int hs = handSize(V);
        if (hs > 0) {
          int r = a.c;
          if (r == NONE || V.res[r] == 0) {
            int k = (int)rng.below(hs);
            for (r = 0; r < 5; ++r) {
              if (k < V.res[r]) break;
              k -= V.res[r];
            }
          }
          V.res[r]--;
          P.res[r]++;
        }
      }
      s.phase = s.returnPhase;
      break;
    }
    case A_KNIGHT:
      P.dev[KNIGHT]--;
      P.devCount--;
      P.knights++;
      s.devPlayed[KNIGHT]++;
      s.devPlayedThisTurn = 1;
      updateLargestArmy(s, p);
      s.returnPhase = s.phase;
      s.phase = PH_ROBBER;
      checkWin(s);
      break;
    case A_ROADBUILD:
      P.dev[ROADBUILD]--;
      P.devCount--;
      s.devPlayed[ROADBUILD]++;
      s.devPlayedThisTurn = 1;
      s.freeRoads = (uint8_t)std::min(2, MAX_ROADS - P.roads);
      s.returnPhase = s.phase;
      s.phase = PH_ROADBUILD;
      if (s.freeRoads == 0 || !anyRoadLegal(s, p)) {
        s.freeRoads = 0;
        s.phase = s.returnPhase;
      }
      break;
    case A_FREEROAD:
      placeRoadAt(s, p, a.a);
      s.freeRoads--;
      if (s.freeRoads == 0 || P.roads >= MAX_ROADS || !anyRoadLegal(s, p)) {
        s.freeRoads = 0;
        s.phase = s.returnPhase;
      }
      checkWin(s);
      break;
    case A_YOP:
      P.dev[YOP]--;
      P.devCount--;
      s.devPlayed[YOP]++;
      s.devPlayedThisTurn = 1;
      if (s.bank[a.a]) {
        s.bank[a.a]--;
        P.res[a.a]++;
      }
      if (s.bank[a.b]) {
        s.bank[a.b]--;
        P.res[a.b]++;
      }
      break;
    case A_MONO: {
      P.dev[MONO]--;
      P.devCount--;
      s.devPlayed[MONO]++;
      s.devPlayedThisTurn = 1;
      int r = a.a;
      for (int i = 0; i < s.numPlayers; ++i) {
        if (i == p) continue;
        P.res[r] += s.pl[i].res[r];
        s.pl[i].res[r] = 0;
      }
      break;
    }
    case A_ROAD:
      pay(s, p, COST_ROAD);
      placeRoadAt(s, p, a.a);
      checkWin(s);
      break;
    case A_SETTLE:
      pay(s, p, COST_SETTLE);
      placeSettlementAt(s, p, a.a);
      checkWin(s);
      break;
    case A_CITY:
      pay(s, p, COST_CITY);
      s.vOwn[a.a] |= 8;
      P.settlements--;
      P.cities++;
      checkWin(s);
      break;
    case A_BUYDEV: {
      pay(s, p, COST_DEV);
      int ty = a.c;
      int dist[5];
      drawDistribution(s, dist);
      if (ty == NONE || dist[ty] == 0) {
        int tot = dist[0] + dist[1] + dist[2] + dist[3] + dist[4];
        int k = (int)rng.below(tot > 0 ? tot : 1);
        for (ty = 0; ty < 4; ++ty) {
          if (k < dist[ty]) break;
          k -= dist[ty];
        }
      }
      P.devNew[ty]++;
      P.devCount++;
      checkWin(s);
      break;
    }
    case A_MARITIME: {
      int ratio = maritimeRatio(P, a.a);
      P.res[a.a] -= (uint8_t)ratio;
      s.bank[a.a] += (uint8_t)ratio;
      P.res[a.b]++;
      s.bank[a.b]--;
      break;
    }
    case A_TRADE: {
      Player& Q = s.pl[a.c];
      for (int r = 0; r < 5; ++r) {
        P.res[r] = (uint8_t)(P.res[r] - a.give[r] + a.get[r]);
        Q.res[r] = (uint8_t)(Q.res[r] + a.give[r] - a.get[r]);
      }
      break;
    }
    case A_END:
      endTurn(s);
      break;
    default:
      break;
  }
}

uint64_t hashState(const State& s) {
  // four independent lanes (a single chain of multiplies waits on itself), folded at the end
  const unsigned char* b = reinterpret_cast<const unsigned char*>(&s);
  constexpr size_t W = sizeof(State) / 8;
  uint64_t h[4] = {0x9E3779B97F4A7C15ULL, 0xC2B2AE3D27D4EB4FULL, 0x165667B19E3779F9ULL, 0x27D4EB2F165667C5ULL};
  size_t i = 0;
  for (; i + 4 <= W; i += 4)
    for (int k = 0; k < 4; ++k) {
      uint64_t w;
      memcpy(&w, b + 8 * (i + k), 8);
      h[k] = (h[k] ^ w) * 0xff51afd7ed558ccdULL;
      h[k] ^= h[k] >> 33;
    }
  for (; i < W; ++i) {
    uint64_t w;
    memcpy(&w, b + 8 * i, 8);
    h[0] = (h[0] ^ w) * 0xff51afd7ed558ccdULL;
    h[0] ^= h[0] >> 33;
  }
  uint64_t r = h[0];
  for (int k = 1; k < 4; ++k) {
    r = (r ^ h[k]) * 0xc4ceb9fe1a85ec53ULL;
    r ^= r >> 29;
  }
  return r;
}

State makeView(const State& s, int persp) {
  State v = s;
  for (int i = 0; i < s.numPlayers; ++i) {
    if (i == persp || (s.teamMode && sameTeam(s, i, persp))) continue;
    memset(v.pl[i].dev, 0, 5);
    memset(v.pl[i].devNew, 0, 5);
  }
  return v;
}

// ---------------------------------------------------------------- debug

static std::string resStr(const uint8_t* r) {
  std::string out;
  const char* ab = "WBSGO";  // wood brick sheep grain(wheat) ore
  for (int i = 0; i < 5; ++i)
    if (r[i]) {
      if (!out.empty()) out += ' ';
      out += std::to_string(r[i]) + ab[i];
    }
  return out.empty() ? "-" : out;
}

std::string actionStr(const Action& a) {
  char buf[128];
  switch (a.type) {
    case A_SETUP_SETTLE: snprintf(buf, sizeof buf, "setup-settle v%d", a.a); break;
    case A_SETUP_ROAD: snprintf(buf, sizeof buf, "setup-road e%d", a.a); break;
    case A_ROLL: snprintf(buf, sizeof buf, "roll"); break;
    case A_KNIGHT: snprintf(buf, sizeof buf, "play knight"); break;
    case A_ROADBUILD: snprintf(buf, sizeof buf, "play road-building"); break;
    case A_YOP: snprintf(buf, sizeof buf, "play year-of-plenty %s+%s", RES_NAME[a.a], RES_NAME[a.b]); break;
    case A_MONO: snprintf(buf, sizeof buf, "play monopoly %s", RES_NAME[a.a]); break;
    case A_DISCARD: snprintf(buf, sizeof buf, "discard %s", resStr(a.give).c_str()); break;
    case A_ROBBER:
      if (a.b == NONE) snprintf(buf, sizeof buf, "robber h%d", a.a);
      else snprintf(buf, sizeof buf, "robber h%d steal from P%d", a.a, a.b);
      break;
    case A_ROAD: snprintf(buf, sizeof buf, "road e%d", a.a); break;
    case A_SETTLE: snprintf(buf, sizeof buf, "settlement v%d", a.a); break;
    case A_CITY: snprintf(buf, sizeof buf, "city v%d", a.a); break;
    case A_BUYDEV: snprintf(buf, sizeof buf, "buy dev"); break;
    case A_MARITIME: snprintf(buf, sizeof buf, "bank %s -> %s", RES_NAME[a.a], RES_NAME[a.b]); break;
    case A_TRADE:
      snprintf(buf, sizeof buf, "trade with P%d: give %s, get %s", a.c, resStr(a.give).c_str(), resStr(a.get).c_str());
      break;
    case A_END: snprintf(buf, sizeof buf, "end turn"); break;
    case A_FREEROAD: snprintf(buf, sizeof buf, "free road e%d", a.a); break;
    default: snprintf(buf, sizeof buf, "?"); break;
  }
  return buf;
}

std::string stateSummary(const State& s) {
  std::string out;
  char buf[256];
  snprintf(buf, sizeof buf, "turn %d cur P%d phase %d robber h%d bank %s LR %d LA %d\n", s.turn, s.cur, s.phase, s.robber,
           resStr(s.bank).c_str(), s.longestRoad == NONE ? -1 : s.longestRoad,
           s.largestArmy == NONE ? -1 : s.largestArmy);
  out += buf;
  for (int i = 0; i < s.numPlayers; ++i) {
    const Player& P = s.pl[i];
    snprintf(buf, sizeof buf, "  P%d vp %d (pub %d) res [%s] dev %d kn %d S%d C%d R%d len %d\n", i, totalVP(s, i),
             publicVP(s, i), resStr(P.res).c_str(), P.devCount, P.knights, P.settlements, P.cities, P.roads,
             P.roadLen);
    out += buf;
  }
  return out;
}

bool checkInvariants(const State& s, std::string* err) {
  auto fail = [&](const char* m) {
    if (err) *err = m;
    return false;
  };
  for (int r = 0; r < 5; ++r) {
    int tot = s.bank[r];
    for (int i = 0; i < s.numPlayers; ++i) tot += s.pl[i].res[r];
    if (tot != 19) return fail("resource conservation");
  }
  int devTot = 0;
  for (int t = 0; t < 5; ++t) {
    int n = s.devPlayed[t];
    for (int i = 0; i < s.numPlayers; ++i) n += s.pl[i].dev[t] + s.pl[i].devNew[t];
    if (n > DEV_INIT[t]) return fail("dev overflow");
    devTot += n;
  }
  if (devTot + deckSize(s) != DEV_TOTAL) return fail("dev conservation");
  for (int i = 0; i < s.numPlayers; ++i) {
    const Player& P = s.pl[i];
    int dc = 0;
    for (int t = 0; t < 5; ++t) dc += P.dev[t] + P.devNew[t];
    if (dc != P.devCount) return fail("devCount mismatch");
    int ns = 0, nc = 0, nr = 0;
    for (int v = 0; v < NV; ++v)
      if (owner(s, v) == i) (isCity(s, v) ? nc : ns)++;
    for (int e = 0; e < NE; ++e)
      if (s.eOwn[e] == i + 1) ++nr;
    if (ns != P.settlements || nc != P.cities || nr != P.roads) return fail("piece count mismatch");
    if (P.settlements > MAX_SETTLE || P.cities > MAX_CITY || P.roads > MAX_ROADS) return fail("piece limit");
    if (computeRoadLen(s, i) != P.roadLen) return fail("road length stale");
  }
  for (int v = 0; v < NV; ++v)
    if (s.vOwn[v]) {
      const Topology& t = topo();
      for (int j = 0; j < t.vertVertN[v]; ++j)
        if (s.vOwn[t.vertVert[v][j]]) return fail("distance rule");
    }
  return true;
}

}  // namespace catanai
