// Players: a random baseline and the search agent, plus the game loop.
#pragma once
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "core.h"
#include "eval.h"
#include "search.h"
#include "tracker.h"

namespace catanai {

class Agent {
 public:
  virtual ~Agent() = default;
  // `s` is the true state; agents only look at what their player can see.
  virtual Action act(const State& s, Rng& rng) = 0;
  virtual bool acceptTrade(const State& s, const Action& offer, int me, Rng& rng) = 0;
  virtual void tradeRejected(const State& s, const Action& offer) {}
  virtual std::string name() const = 0;
  // Called once per game with this agent's seat, and after every event.
  virtual void startGame(const State& s, int seat) {}
  virtual void observe(const State& before, const Action& a, const State& after, int actor) {}
};

class RandomAgent : public Agent {
 public:
  Action act(const State& s, Rng& rng) override;
  bool acceptTrade(const State&, const Action&, int, Rng&) override { return false; }
  std::string name() const override { return "random"; }
};

class SearchAgent : public Agent {
 public:
  SearchAgent(std::unique_ptr<Evaluator> ev, const SearchParams& prm)
      : ev_(std::move(ev)), prm_(prm), planner_(ev_.get(), prm) {}
  Action act(const State& s, Rng& rng) override;
  bool acceptTrade(const State& s, const Action& offer, int me, Rng& rng) override;
  void tradeRejected(const State& s, const Action& offer) override;
  std::string name() const override { return ev_->name(); }
  void startGame(const State& s, int seat) override;
  void observe(const State& before, const Action& a, const State& after, int actor) override;
  const CardTracker& tracker() const { return tracker_; }
  Evaluator* evaluator() { return ev_.get(); }
  SearchParams& params() { return prm_; }
  // Ranked root options from the most recent main-phase decision (for analysis tools).
  const std::vector<TurnPlanner::Choice>& lastChoices() const { return lastChoices_; }

 private:
  Action setupSettle(const State& v, int me, Rng& rng);
  Action setupRoad(const State& v, int me, Rng& rng);
  void greedySetup(State& c);
  Action preroll(const State& s, const State& v, int me, Rng& rng);
  // the likely worlds of other players' hands (just the most likely one unless worldAvg > 1)
  void worldsFor(const State& s, int me, std::vector<std::pair<State, double>>& out) const;
  // root options of the turn planner in each world, values averaged by the worlds' weights
  Action decideOverWorlds(const std::vector<std::pair<State, double>>& ws, int me, Rng& rng);
  // a position before the roll (`c.cur` to roll) averaged over the totals, each judged by the net
  float rollAverage(const State& c, int me);
  // a robber move: the steal averaged over the victim's cards, then the position judged by the net
  // (roll = false) or averaged over the coming roll (roll = true)
  float robberValue(const State& k, const Action& a, int me, bool roll);
  Action discard(const State& v, int me, Rng& rng);
  Vec ev(const State& s, int persp);
  State viewFor(const State& s, int me) const;

  std::unique_ptr<Evaluator> ev_;
  int offerTurn_ = -1;               // turn of the offers counted in offerCount_
  std::array<int, MAXP> offerCount_{};  // offers received from each player this turn
  SearchParams prm_;
  TurnPlanner planner_;
  int plannedRoad_ = -1;
  std::vector<Action> rejected_;
  int rejectedTurn_ = -1;
  std::vector<TurnPlanner::Choice> lastChoices_;
  CardTracker tracker_;
  int seat_ = -1;
};

struct GameStats {
  int winner = NONE;
  int turns = 0;
  int tradesProposed = 0, tradesAccepted = 0;
};

// Plays until the game ends or maxTurns is exceeded (no winner then).
// onRecord is called on every position where a turn just ended and after each
// setup placement; it is how self-play collects training positions.
// onDecide (optional) is called with the position before every agent decision.
GameStats playGame(State& s, Agent* const* seats, Rng& rng, int maxTurns,
                   const std::function<void(const State&)>& onRecord = nullptr, bool verbose = false,
                   const std::function<void(const State&)>& onDecide = nullptr);

}  // namespace catanai
