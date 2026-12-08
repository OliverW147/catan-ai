// Core Catan rules engine: board topology, game state, actions and rules.
// The state is a small POD struct so it can be copied cheaply during search.
#pragma once
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace catanai {

constexpr int NH = 19, NV = 54, NE = 72, NPORTS = 9, MAXP = 4, NRES = 5, NDEV = 5;
constexpr uint8_t NONE = 255;

enum Res : uint8_t { WOOD = 0, BRICK = 1, SHEEP = 2, WHEAT = 3, ORE = 4, DESERT = 5 };
enum Dev : uint8_t { KNIGHT = 0, VPCARD = 1, ROADBUILD = 2, YOP = 3, MONO = 4 };
constexpr uint8_t PORT_GENERIC = 5;  // port types 0..4 are 2:1 for that resource

extern const char* RES_NAME[6];
extern const char* DEV_NAME[5];

constexpr uint8_t COST_ROAD[5] = {1, 1, 0, 0, 0};
constexpr uint8_t COST_SETTLE[5] = {1, 1, 1, 1, 0};
constexpr uint8_t COST_CITY[5] = {0, 0, 0, 2, 3};
constexpr uint8_t COST_DEV[5] = {0, 0, 1, 1, 1};
constexpr uint8_t DEV_INIT[5] = {14, 5, 2, 2, 2};
constexpr int DEV_TOTAL = 25;
constexpr int MAX_ROADS = 15, MAX_SETTLE = 5, MAX_CITY = 4;

inline int pipsOf(int n) { return (n < 2 || n > 12 || n == 7) ? 0 : 6 - std::abs(7 - n); }

// splitmix64: small, fast, good enough for simulation.
struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed = 1) : s(seed) {}
  uint64_t next() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    return z ^ (z >> 31);
  }
  uint32_t below(uint32_t n) { return (uint32_t)(((next() >> 32) * (uint64_t)n) >> 32); }
  double uniform() { return (next() >> 11) * (1.0 / 9007199254740992.0); }
};

// Board graph. Hexes are pointy-top; coordinates are scaled so every
// hex centre and corner has integer (x, y).
struct Topology {
  int hexX[NH], hexY[NH];
  int hexVert[NH][6];  // corners clockwise from the top
  int hexNbr[NH][6], hexNbrN[NH];
  int vertX[NV], vertY[NV];
  int vertHex[NV][3], vertHexN[NV];
  int vertVert[NV][3], vertVertN[NV];
  int vertEdge[NV][3], vertEdgeN[NV];
  int edgeVert[NE][2];
  int portEdge[NPORTS];
  int vertPort[NV];  // port slot touching this vertex, or -1
  unsigned portGen;  // bumped by setPortEdges (starts at 0: the topology is zeroed when built)
  // 12 board symmetries (6 rotations x optional mirror) as index permutations
  int symHex[12][NH], symVert[12][NV], symEdge[12][NE];
  int edgeBetween(int a, int b) const;
};
const Topology& topo();
// Move the 9 harbours to other coastal edges (to mirror another program's board).
// Process-wide; call before play starts.
void setPortEdges(const int edges[NPORTS]);

struct Player {
  uint8_t res[5];
  uint8_t dev[5];     // unplayed dev cards owned since before this turn (VP cards included)
  uint8_t devNew[5];  // dev cards bought this turn (not playable yet)
  uint8_t devCount;   // total unplayed dev cards; public information
  uint8_t knights;    // knights played
  uint8_t settlements, cities, roads;  // pieces on the board
  uint8_t roadLen;    // current longest continuous road
  uint8_t portMask;   // bit r: 2:1 port for resource r; bit 5: 3:1 port
  uint8_t pad[2];
};

enum Phase : uint8_t {
  PH_SETUP_SETTLE,
  PH_SETUP_ROAD,
  PH_PREROLL,
  PH_DISCARD,
  PH_ROBBER,
  PH_MAIN,
  PH_ROADBUILD,
  PH_OVER
};

// the balanced dice as part of the position (see BalancedDice below for the rules), so
// the evaluation can see what the next rolls are likely to be. Only used when balancedDice is set.
struct DiceDeck {
  uint8_t left[11];      // cards left in the deck for totals 2..12
  uint8_t cards;         // cards left in all (36 when fresh)
  uint8_t recent[5];     // the last rolls, oldest first
  uint8_t nRecent;
  uint8_t sevens[MAXP];  // 7s rolled by each player
  uint8_t streakHolder;  // player on a run of 7s, or NONE
  uint8_t streakCount;
  uint8_t thrown;        // players who have rolled at least once (bits)
};

struct State {
  uint16_t turn;  // counts individual player turns, starting at 1 after setup
  // board layout (fixed for the game)
  uint8_t hexRes[NH];
  uint8_t hexNum[NH];
  uint8_t portType[NPORTS];
  // pieces
  uint8_t vOwn[NV];  // 0 = empty, else (player + 1) | 8 if city
  uint8_t eOwn[NE];  // 0 = empty, else player + 1
  Player pl[MAXP];
  uint8_t bank[5];
  uint8_t devPlayed[5];  // public count of played dev cards per type
  uint8_t team[MAXP];    // team id per player (FFA: team[i] = i)
  uint8_t discardNeed[MAXP];
  uint8_t numPlayers;
  uint8_t cur;
  uint8_t phase;
  uint8_t robber;
  uint8_t devPlayedThisTurn;
  uint8_t setupStep;
  uint8_t lastSetupVert;
  uint8_t freeRoads;
  uint8_t returnPhase;  // phase to resume after robber / road building
  uint8_t discardMask;  // bit i set: player i still has to discard
  uint8_t largestArmy;  // player or NONE
  uint8_t longestRoad;  // player or NONE
  uint8_t winner;       // player or NONE
  uint8_t tradesProposed;
  uint8_t lastRoll;
  uint8_t vpToWin;
  uint8_t teamMode;
  uint8_t discardLimit;    // a 7 makes players with more cards than this discard (0 = the standard 7)
  uint8_t friendlyRobber;  // the robber can't go next to an opponent showing 2 points or fewer
  uint8_t balancedDice;    // rolls come from the balanced dice (see BalancedDice)
  DiceDeck dice;           // their state (fresh deck when the game has ordinary dice)
  uint8_t pad[2];
};
static_assert(sizeof(State) % 8 == 0, "State must be a multiple of 8 bytes");

enum ActT : uint8_t {
  A_SETUP_SETTLE,  // a = vertex
  A_SETUP_ROAD,    // a = edge
  A_ROLL,          // b = forced dice total (0 = random)
  A_KNIGHT,
  A_ROADBUILD,
  A_YOP,           // a, b = resources
  A_MONO,          // a = resource
  A_DISCARD,       // give[] = cards discarded by the deciding player
  A_ROBBER,        // a = hex, b = victim or NONE, c = forced stolen resource or NONE
  A_ROAD,          // a = edge
  A_SETTLE,        // a = vertex
  A_CITY,          // a = vertex
  A_BUYDEV,        // c = forced card type or NONE
  A_MARITIME,      // a = resource given, b = resource received
  A_TRADE,         // c = partner; give[] from current player, get[] from partner
  A_END,
  A_FREEROAD,      // a = edge
  A_COUNT
};

struct Action {
  uint8_t type = A_END, a = 0, b = 0, c = NONE;
  uint8_t give[5] = {0, 0, 0, 0, 0};
  uint8_t get[5] = {0, 0, 0, 0, 0};
  bool sameAs(const Action& o) const {
    return type == o.type && a == o.a && b == o.b && c == o.c && !memcmp(give, o.give, 5) &&
           !memcmp(get, o.get, 5);
  }
};

struct GameOptions {
  int numPlayers = 4;
  bool teams = false;  // 2v2: players 0,2 vs 1,3 (alternating seats)
  bool no68Adjacent = false;   // shuffled numbers only: no 6 or 8 next to another
  bool spiralNumbers = false;  // numbers laid along the official spiral (the 1v1 variant)
  int vpToWin = 10;
  int discardLimit = 7;
  bool friendlyRobber = false;
  bool balancedDice = false;
};

inline int discardLimitOf(const State& s) { return s.discardLimit ? s.discardLimit : 7; }
// true when the game is not played by the standard rules (ensemble members can be limited to it)
inline bool variantRules(const State& s) { return s.vpToWin != 10 || s.friendlyRobber || discardLimitOf(s) != 7 || s.balancedDice; }

// "Balanced dice": a 36-card deck of dice pairs, reshuffled when fewer than 13 are
// left; a total's weight drops 34% for each time it came up in the last 5 rolls; the weight of 7
// is scaled by how far the roller is below their share of the 7s so far, and lowered for the
// player on a 7 streak (raised for the others).
struct BalancedDice {
  int left[13], cards = 36, recent[5], nRecent = 0, recentCount[13] = {};
  int sevens[8] = {}, totalSevens = 0, streakHolder = -1, streakCount = 0;
  unsigned thrown = 0;
  BalancedDice() { reshuffle(); }
  void reshuffle() {
    static const int full[13] = {0, 0, 1, 2, 3, 4, 5, 6, 5, 4, 3, 2, 1};
    for (int t = 0; t < 13; ++t) left[t] = full[t];
    cards = 36;
  }
  int draw(int player, Rng& rng);
};

// The same rules on the deck in a State: a fresh deck, the chance of each total (2..12) when
// `roller` rolls next, a draw from those chances, and recording a roll (apply does this for every
// roll in a balanced-dice game, so searches that force a total keep the deck right too).
void diceFresh(DiceDeck& d);
void diceOdds(const State& s, int roller, double p[13]);
int diceDraw(const State& s, int roller, Rng& rng);
void diceRecord(State& s, int roller, int total);

void newGame(State& s, const GameOptions& opt, Rng& rng);

inline int owner(const State& s, int v) { return (s.vOwn[v] & 7) - 1; }
inline bool isCity(const State& s, int v) { return (s.vOwn[v] & 8) != 0; }
inline bool sameTeam(const State& s, int a, int b) { return s.team[a] == s.team[b]; }
inline int handSize(const Player& p) { return p.res[0] + p.res[1] + p.res[2] + p.res[3] + p.res[4]; }
inline bool canAfford(const Player& p, const uint8_t* cost) {
  for (int r = 0; r < 5; ++r)
    if (p.res[r] < cost[r]) return false;
  return true;
}
inline int maritimeRatio(const Player& p, int r) {
  return ((p.portMask >> r) & 1) ? 2 : ((p.portMask >> 5) & 1) ? 3 : 4;
}

int decider(const State& s);
int publicVP(const State& s, int p);
int totalVP(const State& s, int p);
bool settleSpotFree(const State& s, int v);
bool roadLegal(const State& s, int p, int e);
bool settleLegal(const State& s, int p, int v);
bool anyRoadLegal(const State& s, int p);
int deckSize(const State& s);
// Dev cards that `persp` cannot see (the deck plus other players' hidden cards).
void unseenDev(const State& s, int persp, int out[5]);
// Probability distribution of the next drawn card, as stored in this state.
// In a view state (other players' cards hidden) this is the unseen pool.
void drawDistribution(const State& s, int out[5]);

void legalActions(const State& s, std::vector<Action>& out);
void enumDiscards(const State& s, int p, std::vector<Action>& out, int limit = 1 << 30);
void apply(State& s, const Action& a, Rng& rng);
bool tradeValid(const State& s, const Action& a);
void forceEndTurn(State& s);
uint64_t hashState(const State& s);
int computeRoadLen(const State& s, int p);
// What `p`'s road network could become (an estimate built from the longest trail ending at each
// corner): the longest road after one more road and after two more (joining road pieces across a
// gap counts), and how many roads `p` could build now that lengthen its longest road.
struct RoadPotential {
  int plus1 = 0, plus2 = 0, extend = 0;
};
RoadPotential roadPotential(const State& s, int p);
// Copy of the state as seen by `persp`: other players' dev card types are hidden.
State makeView(const State& s, int persp);

std::string actionStr(const Action& a);
std::string stateSummary(const State& s);
bool checkInvariants(const State& s, std::string* err);

}  // namespace catanai
