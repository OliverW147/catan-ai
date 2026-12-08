#include "features.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstring>

namespace catanai {

int spotPips(const State& s, int v) {
  const Topology& t = topo();
  int sum = 0;
  for (int j = 0; j < t.vertHexN[v]; ++j) sum += pipsOf(s.hexNum[t.vertHex[v][j]]);
  return sum;
}

void computeStats(const State& s, PlayerStats st[MAXP]) {
  const Topology& t = topo();
  memset(st, 0, sizeof(PlayerStats) * MAXP);
  for (int v = 0; v < NV; ++v) {
    int o = owner(s, v);
    if (o < 0) continue;
    int mult = isCity(s, v) ? 2 : 1;
    for (int j = 0; j < t.vertHexN[v]; ++j) {
      int h = t.vertHex[v][j];
      int r = s.hexRes[h];
      if (r == DESERT) continue;
      float pp = (float)(pipsOf(s.hexNum[h]) * mult);
      if (h == s.robber) st[o].blocked += pp;
      else st[o].prod[r] += pp;
    }
  }
  bool freeSpot[NV];
  for (int v = 0; v < NV; ++v) freeSpot[v] = settleSpotFree(s, v);
  for (int p = 0; p < s.numPlayers; ++p) {
    PlayerStats& S = st[p];
    for (int r = 0; r < 5; ++r) {
      S.prodTotal += S.prod[r];
      if (S.prod[r] > 0) S.distinct++;
    }
    // BFS over empty edges from the player's network, up to 2 new roads
    int8_t dist[NV];
    int queue[NV], qh = 0, qt = 0;
    for (int v = 0; v < NV; ++v) {
      dist[v] = 99;
      int o = owner(s, v);
      bool net = (o == p);
      if (!net && o < 0)
        for (int j = 0; j < t.vertEdgeN[v]; ++j)
          if (s.eOwn[t.vertEdge[v][j]] == p + 1) {
            net = true;
            break;
          }
      if (net) {
        dist[v] = 0;
        queue[qt++] = v;
      }
    }
    while (qh < qt) {
      int v = queue[qh++];
      int d = dist[v];
      if (d >= 2) continue;
      int o = owner(s, v);
      if (o >= 0 && o != p) continue;
      for (int j = 0; j < t.vertEdgeN[v]; ++j) {
        int e = t.vertEdge[v][j];
        if (s.eOwn[e]) continue;
        int w = t.edgeVert[e][0] == v ? t.edgeVert[e][1] : t.edgeVert[e][0];
        if (dist[w] > d + 1) {
          dist[w] = (int8_t)(d + 1);
          queue[qt++] = w;
        }
      }
    }
    for (int v = 0; v < NV; ++v) {
      if (!freeSpot[v] || dist[v] > 2) continue;
      if (dist[v] == 0) S.connSpots++;
      S.spotsNear++;
      int sp = spotPips(s, v);
      if (sp > S.bestSpot) S.bestSpot = sp;
    }
  }
}

struct FeatWriter {
  uint16_t* idx;
  float* val;
  int n = 0;
  inline void put(int i, float v) {
    if (v != 0.0f && n < MAX_NNZ) {
      idx[n] = (uint16_t)i;
      val[n] = v;
      ++n;
    }
  }
};

static inline float clamp1(float x) { return x > 1.5f ? 1.5f : x; }

// The hex, corner and road features and the players' production stats depend only on the board
// (tiles, pieces, robber) and the point of view, and the board changes far less often than the
// hands during a search. Each thread keeps the last few boards' results; a hit is checked against
// the whole key, so it gives exactly what extraction would.
namespace {
constexpr int KEY_WORDS = 23, BOARD_SLOTS = 128, BOARD_MAX = 320;
#ifdef CATAN_NO_BOARD_CACHE
constexpr bool kBoardCache = false;  // for checking that the cache changes nothing
#else
constexpr bool kBoardCache = true;
#endif
struct BoardEntry {
  uint64_t key[KEY_WORDS];
  int n = -1;  // features stored (-1 = empty slot)
  uint64_t tag = 0;  // unique per stored block (this thread)
  PlayerStats st[MAXP];
  uint16_t idx[BOARD_MAX];
  float val[BOARD_MAX];
};
thread_local BoardEntry boardCache[BOARD_SLOTS];
// tags are unique across threads too (an evaluator may move between threads): thread number on top
std::atomic<uint64_t> threadCount{0};
thread_local uint64_t boardTags = (threadCount.fetch_add(1) + 1) << 40;

inline void boardKey(const State& s, int persp, int sym, uint64_t key[KEY_WORDS]) {
  static_assert(offsetof(State, eOwn) + NE - offsetof(State, hexRes) == 2 * NH + NPORTS + NV + NE, "board bytes");
  uint8_t* b = reinterpret_cast<uint8_t*>(key);
  memset(key, 0, sizeof(uint64_t) * KEY_WORDS);
  constexpr int nb = 2 * NH + NPORTS + NV + NE;
  memcpy(b, s.hexRes, nb);
  b[nb] = s.robber;
  b[nb + 1] = s.numPlayers;
  b[nb + 2] = (uint8_t)persp;
  b[nb + 3] = (uint8_t)sym;
  unsigned gen = topo().portGen;
  memcpy(b + nb + 4, &gen, sizeof gen);
  static_assert(nb + 4 + sizeof(unsigned) <= KEY_WORDS * 8, "key size");
}
}  // namespace

int extractFeatures(const State& s, int persp, int sym, uint16_t* idx, float* val, FeatBoard* board) {
  const Topology& t = topo();
  FeatWriter w{idx, val};
  const int np = s.numPlayers;
  auto seatOf = [&](int p) { return (p - persp + np) % np; };
  auto knowsDev = [&](int p) { return p == persp || (s.teamMode && sameTeam(s, p, persp)); };
  const int* sh = t.symHex[sym];
  const int* sv = t.symVert[sym];
  const int* se = t.symEdge[sym];

  PlayerStats st[MAXP];
  uint64_t key[KEY_WORDS];
  boardKey(s, persp, sym, key);
  uint64_t hash = 0x9E3779B97F4A7C15ULL;
  for (int k = 0; k < KEY_WORDS; ++k) {
    hash = (hash ^ key[k]) * 0xFF51AFD7ED558CCDULL;
    hash ^= hash >> 32;
  }
  BoardEntry& be = boardCache[hash % BOARD_SLOTS];
  if (kBoardCache && be.n >= 0 && !memcmp(be.key, key, sizeof key)) {
    memcpy(idx, be.idx, sizeof(uint16_t) * be.n);
    memcpy(val, be.val, sizeof(float) * be.n);
    w.n = be.n;
    memcpy(st, be.st, sizeof st);
    if (board) *board = FeatBoard{be.n, be.tag};
  } else {
    // hexes
    for (int h = 0; h < NH; ++h) {
      int base = OFF_HEX + sh[h] * HEX_F;
      w.put(base + s.hexRes[h], 1.0f);
      w.put(base + 6, pipsOf(s.hexNum[h]) / 5.0f);
      if (s.robber == h) w.put(base + 7, 1.0f);
    }
    // vertices
    bool freeSpot[NV];
    for (int v = 0; v < NV; ++v) freeSpot[v] = settleSpotFree(s, v);
    for (int v = 0; v < NV; ++v) {
      int base = OFF_VERT + sv[v] * VERT_F;
      int o = owner(s, v);
      if (o >= 0) w.put(base + (isCity(s, v) ? 4 : 0) + seatOf(o), 1.0f);
      int port = t.vertPort[v];
      if (port >= 0) w.put(base + 8 + s.portType[port], 1.0f);
      if (freeSpot[v]) {
        w.put(base + 14, 1.0f);
        uint8_t seen = 0;
        for (int j = 0; j < t.vertEdgeN[v]; ++j) {
          int ro = s.eOwn[t.vertEdge[v][j]] - 1;
          if (ro >= 0 && !(seen & (1 << ro))) {
            seen |= (uint8_t)(1 << ro);
            w.put(base + 15 + seatOf(ro), 1.0f);
          }
        }
      }
    }
    // edges
    for (int e = 0; e < NE; ++e) {
      int o = s.eOwn[e] - 1;
      if (o >= 0) w.put(OFF_EDGE + se[e] * EDGE_F + seatOf(o), 1.0f);
    }

    computeStats(s, st);
    // what each road network could become (blocking an opponent's join, a road leading nowhere)
    for (int p = 0; p < np; ++p) {
      const RoadPotential rp = roadPotential(s, p);
      const int base = OFF_ROAD + seatOf(p) * ROAD_F;
      w.put(base + 0, rp.plus1 / 10.0f);
      w.put(base + 1, rp.plus2 / 12.0f);
      w.put(base + 2, (rp.plus2 - s.pl[p].roadLen) / 4.0f);
      w.put(base + 3, clamp1(rp.extend / 4.0f));
    }
    if (w.n <= BOARD_MAX) {
      memcpy(be.key, key, sizeof key);
      memcpy(be.idx, idx, sizeof(uint16_t) * w.n);
      memcpy(be.val, val, sizeof(float) * w.n);
      memcpy(be.st, st, sizeof st);
      be.n = w.n;
      be.tag = ++boardTags;
    }
    if (board) *board = FeatBoard{w.n, kBoardCache && w.n <= BOARD_MAX ? be.tag : 0};
  }
  // per-player
  int unseen[5];
  unseenDev(s, persp, unseen);
  int unseenTot = unseen[0] + unseen[1] + unseen[2] + unseen[3] + unseen[4];
  float pVP = unseenTot > 0 ? (float)unseen[VPCARD] / unseenTot : 0.0f;
  int maxRoad[MAXP], maxKn[MAXP];
  for (int p = 0; p < np; ++p) {
    maxRoad[p] = 0;
    maxKn[p] = 0;
    for (int q = 0; q < np; ++q)
      if (q != p) {
        maxRoad[p] = std::max<int>(maxRoad[p], s.pl[q].roadLen);
        maxKn[p] = std::max<int>(maxKn[p], s.pl[q].knights);
      }
  }
  for (int p = 0; p < np; ++p) {
    const Player& P = s.pl[p];
    const PlayerStats& S = st[p];
    int base = OFF_SEAT + seatOf(p) * SEAT_F;
    int hs = handSize(P);
    for (int r = 0; r < 5; ++r) w.put(base + r, P.res[r] / 4.0f);
    w.put(base + 5, hs / 8.0f);
    w.put(base + 6, hs > discardLimitOf(s) ? 1.0f : 0.0f);
    w.put(base + 7, P.devCount / 3.0f);
    bool kd = knowsDev(p);
    if (kd)
      for (int d = 0; d < 5; ++d) w.put(base + 8 + d, (P.dev[d] + P.devNew[d]) / 2.0f);
    w.put(base + 13, P.knights / 3.0f);
    w.put(base + 14, s.largestArmy == p ? 1.0f : 0.0f);
    w.put(base + 15, s.longestRoad == p ? 1.0f : 0.0f);
    w.put(base + 16, P.roadLen / 8.0f);
    int pub = publicVP(s, p);
    float est = kd ? (float)totalVP(s, p) : pub + P.devCount * pVP;
    w.put(base + 17, pub / 10.0f);
    w.put(base + 18, est / 10.0f);
    w.put(base + 19, P.settlements / 5.0f);
    w.put(base + 20, P.cities / 4.0f);
    w.put(base + 21, P.roads / 15.0f);
    for (int r = 0; r < 5; ++r) w.put(base + 22 + r, S.prod[r] / 8.0f);
    w.put(base + 27, S.prodTotal / 20.0f);
    w.put(base + 28, S.blocked / 6.0f);
    for (int k = 0; k < 6; ++k)
      if ((P.portMask >> k) & 1) w.put(base + 29 + k, 1.0f);
    w.put(base + 35, clamp1(S.connSpots / 3.0f));
    w.put(base + 36, S.bestSpot / 13.0f);
    w.put(base + 37, S.distinct / 5.0f);
    w.put(base + 38, canAfford(P, COST_ROAD) ? 1.0f : 0.0f);
    w.put(base + 39, canAfford(P, COST_SETTLE) ? 1.0f : 0.0f);
    w.put(base + 40, canAfford(P, COST_CITY) ? 1.0f : 0.0f);
    w.put(base + 41, canAfford(P, COST_DEV) ? 1.0f : 0.0f);
    int missS = 0, missC = 0;
    for (int r = 0; r < 5; ++r) {
      missS += std::max(0, COST_SETTLE[r] - P.res[r]);
      missC += std::max(0, COST_CITY[r] - P.res[r]);
    }
    w.put(base + 42, missS / 4.0f);
    w.put(base + 43, missC / 5.0f);
    w.put(base + 44, (s.vpToWin - est) / 10.0f);
    w.put(base + 45, P.settlements >= MAX_SETTLE ? 1.0f : 0.0f);
    w.put(base + 46, (P.roadLen - maxRoad[p]) / 5.0f);
    w.put(base + 47, (P.knights - maxKn[p]) / 3.0f);
  }

  // global
  int g = OFF_GLOB;
  w.put(g + seatOf(s.cur), 1.0f);
  bool setup = s.phase == PH_SETUP_SETTLE || s.phase == PH_SETUP_ROAD;
  w.put(g + 4, setup ? 1.0f : 0.0f);
  w.put(g + 5, setup ? (float)s.setupStep / (2 * np) : 0.0f);
  for (int r = 0; r < 5; ++r) w.put(g + 6 + r, s.bank[r] / 19.0f);
  w.put(g + 11, deckSize(s) / 25.0f);
  for (int d = 0; d < 5; ++d) w.put(g + 12 + d, (float)unseen[d] / DEV_INIT[d]);
  w.put(g + 17, std::min(1.0f, s.turn / 200.0f));
  w.put(g + 18 + (np - 2), 1.0f);
  w.put(g + 21, s.devPlayedThisTurn ? 1.0f : 0.0f);
  bool mid = !setup && s.phase != PH_PREROLL && s.phase != PH_OVER;
  w.put(g + 22, mid ? 1.0f : 0.0f);
  w.put(g + 23, s.teamMode ? 1.0f : 0.0f);

  // balanced dice (1v1 variant): the future rolls depend only on the deck, the last 5 rolls and the
  // players' 7 counts, all in the State. The net gets them as how the odds of the next roll and of
  // the one after (by the following player, as if from this deck: its own 7 share) differ from fair
  // dice, how the mix left in the deck differs (the rolls up to the reshuffle), and how far into the
  // deck the game is. All zero for a fresh deck.
  if (s.balancedDice) {
    static const float WAYS[13] = {0, 0, 1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1};
    const int roller = s.phase == PH_PREROLL ? s.cur : (s.cur + 1) % np;
    double p[13], p2[13];
    diceOdds(s, roller, p);
    diceOdds(s, (roller + 1) % np, p2);
    const DiceDeck& d = s.dice;
    for (int t = 2; t <= 12; ++t) {
      const float fair = WAYS[t] / 36.0f;
      w.put(OFF_DICE + t - 2, ((float)p[t] - fair) * 6.0f);
      if (d.cards >= 13) w.put(OFF_DICE + 11 + t - 2, ((float)d.left[t - 2] / d.cards - fair) * 6.0f);
      w.put(OFF_DICE + 23 + t - 2, ((float)p2[t] - fair) * 6.0f);
    }
    if (d.cards >= 13) w.put(OFF_DICE + 22, (36 - d.cards) / 24.0f);
  }
  return w.n;
}

}  // namespace catanai
