// Turn planner: expectimax over the current player's whole turn.
//
// Decision nodes are the current player's choices (builds, dev cards, bank
// trades, robber placement, domestic trade offers). Chance nodes are dev card
// draws and robber steals. Leaves are "turn ended" positions scored by the
// evaluator. Every player is assumed to maximise its own (team's) win chance.
#pragma once
#include <array>
#include <memory>
#include <unordered_map>
#include <vector>

#include "core.h"
#include "eval.h"

namespace catanai {

using Vec = std::array<float, MAXP>;

struct SearchParams {
  int evalBudget = 400;      // leaf evaluations per decision
  int expandK = 3;           // children searched deeper at each node (best by quick value)
  int robberK = 3;           // robber placements kept after the heuristic pre-filter
  bool trades = true;        // consider offering domestic trades
  int maxTradeCands = 6;     // domestic trade candidates searched per decision
  int maxGive = 99;          // most cards we offer in one domestic trade (host engines may cap it)
  int wideTrades = 4;        // extra offers from screening every 1-2 card offer by one evaluation each
  int maxOffers = 3;         // domestic offers per turn
  float tradeMargin = 0.0f;  // partner's predicted win chance must rise by more than this
  int respondBudget = 120;   // evaluations used to judge an incoming offer
  int acceptFree = 3;        // offers per player and turn judged on plain gain (normal negotiation)
  float acceptMargin = 0.02f; // after those, our win chance must rise by more than this: a player who
                             // keeps offering is selecting for our estimate's errors in its favour
  float acceptRel = 0.0f;    // ... and by more than this fraction of the offerer's own (predicted) gain
  float eps = 0.0f;          // exploration: probability of a random pick among the top 3
  float setupTemp = 0.0f;    // softmax temperature (in win probability) for setup picks
  int discardLimit = 300;    // above this many discard options, discard greedily
  bool useTracker = true;    // plan with card-counted hand estimates instead of the true hands
  int worldAvg = 0;          // >1: robber and monopoly decisions averaged over this many likely hands
  bool diceBlind = false;    // see a fresh balanced-dice deck (as the assistant without the game's rolls)
  bool prerollDice = false;  // a knight before the roll (and its robber move): averaged over the roll
                             // (always on with balanced dice: 1v1 variant +2.5; fair dice: no effect)
  // Play-strength options (more thinking time per move):
  int setupLookahead = 0;    // re-score the top K setup placements by playing out the rest of the draft
  int setupPair = 0;         // placing twice in a row: re-score the top K first spots with their best second spot
  int setupSearch = 0;       // 2-player drafts: search the rest of the draft, each player weighing its K best spots
  int setupDepth = 0;        // >0: do it in every game type, searching this many placements ahead (then greedy)
  int deepTop = 0;           // re-score the top K moves with a 2-ply search (next player's turn, all dice rolls)
  int deepLeafBudget = 24;   // (unused by the current deep re-scoring)
  int deepSamples = 3;       // samples for re-scored moves with a random outcome
  int deepOppBudget = 60;    // evaluations for each simulated opponent turn
};

// Sum of win probabilities over `player`'s team.
inline float objective(const State& s, int player, const Vec& v) {
  if (!s.teamMode) return v[player];
  float t = 0.0f;
  for (int i = 0; i < s.numPlayers; ++i)
    if (s.team[i] == s.team[player]) t += v[i];
  return t;
}

// Robber placements worth considering, best first (cheap heuristic).
void robberCandidates(const State& s, int me, int k, std::vector<Action>& out);

// Resolve pending discards: each discarding player drops cards greedily to
// maximise its own evaluation (used when simulating other players' turns).
void resolveDiscardsGreedy(State& s, Evaluator* ev);

class TurnPlanner {
 public:
  struct Choice {
    Action a;
    Vec v;
  };
  TurnPlanner(Evaluator* ev, const SearchParams& prm) : ev_(ev), prm_(prm) {}

  // Best action for the current player of `view` (phases ROBBER, MAIN, ROADBUILD),
  // evaluating positions from `persp`'s point of view.
  Action decide(const State& view, int persp, Rng& rng, const std::vector<Action>& excluded,
                std::vector<Choice>* rootOut = nullptr);
  // Value of the current player's best continuation of the turn.
  Vec value(const State& view, int persp, int budget, const std::vector<Action>& excluded);

  Vec evalAs(const State& s, int persp);
  int evalsUsed() const { return evals_; }
  SearchParams& params() { return prm_; }

  // Value of a position in the placement draft: every remaining settlement and road is placed
  // greedily (each player takes the spot its evaluation likes best), then the end of the draft
  // is judged. A static evaluation can't see which spots are still open, so it jumps when a
  // good spot is taken; this one only moves when a placement differs from the best.
  Vec setupValue(const State& s, int persp);
  // The same, but the player placing now takes the best of its `topK` most promising options
  // judged by setupValue (what the assistant's list and setup lookahead do).
  Vec setupBestValue(const State& s, int persp, int topK);
  // Value after player `q` placed (settlement and road): when `q` places again straight away
  // (the turn at the end of the first round), its second spot is chosen together with the
  // first, so a pair of spots is worth the same whichever of the two is placed first.
  Vec setupAfter(const State& c, int persp, int q);
  // The rest of the draft searched as a game tree: the player placing weighs its `width` best
  // spots (each with its best road, by the value right after placing) and takes the one whose
  // searched outcome is best for it, so every reply is the one that hurts you most, not just
  // the one that looks best on its own. The last placement of the draft weighs every spot.
  // Placements more than `depth` ahead are completed greedily (setupValue). Values are judged
  // from persp's seat throughout. With depth >= the placements left, the value at any point
  // equals the value found again later if everyone plays the searched moves.
  Vec draftValue(const State& s, int persp, int depth, int width);

  // Expected value after the next player's best turn, over all dice rolls.
  // `s` must be the position right after a turn ended (next player to roll).
  Vec nextTurnValue(const State& s, int persp);

 private:
  Vec search(const State& s, int depth, std::vector<Choice>* rootOut);
  Vec leaf(const State& s);
  Vec eval(const State& s);
  Vec childValue(const State& s, const Action& a, bool full, int depth);
  bool turnOver(const State& s) const {
    return s.phase == PH_OVER || s.cur != planner_ || s.phase == PH_PREROLL;
  }
  void genTrades(const State& s, std::vector<Action>& out) const;
  void addWideTrades(const State& s, std::vector<Action>& out);
  bool isExcluded(const Action& a) const;

  Evaluator* ev_;
  SearchParams prm_;
  int planner_ = 0, persp_ = 0;
  int evals_ = 0, budget_ = 0;
  const std::vector<Action>* excluded_ = nullptr;
  // positions already searched this decision: open addressing, emptied by bumping the generation
  struct TTEntry {
    uint64_t key;
    uint32_t gen;
    Vec v;
  };
  std::vector<TTEntry> tt_;
  uint32_t ttGen_ = 1;
  size_t ttUsed_ = 0;
  const Vec* ttFind(uint64_t key) const;
  void ttStore(uint64_t key, const Vec& v);
  void ttClear();
  // scratch lists for each level of the search (reused, so a node allocates nothing)
  struct NodeBuf {
    std::vector<Action> acts;
    std::vector<Vec> q;
    std::vector<float> sc;
    std::vector<char> must, exact;
    std::vector<int> order;
  };
  std::vector<std::unique_ptr<NodeBuf>> bufs_;
  int frames_ = 0;
  bool deepLeaves_ = false;  // leaves use nextTurnValue instead of a static evaluation
  std::unique_ptr<TurnPlanner> opp_;  // simulates the next player's turn
  std::unique_ptr<TurnPlanner> sub_;  // finishes our own turn during deep re-scoring
};

}  // namespace catanai
