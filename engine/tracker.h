// Card tracker: what one player can deduce about everyone's resource cards.
//
// It keeps a set of possible "worlds" (a full assignment of resource hands
// to all players) with probabilities. Public events (production, builds,
// trades, discards, monopoly, year of plenty) are applied to every world and
// worlds that would go negative are dropped. A steal between two other
// players splits each world by the card that might have been taken,
// weighted by how many of each the victim held in that world.
#pragma once
#include <utility>
#include <vector>

#include "core.h"

namespace catanai {

class CardTracker {
 public:
  void reset(const State& s, int observer);
  // Update from one event: the state before and after `a`, done by `actor`.
  void observe(const State& before, const Action& a, const State& after, int actor);
  // Replace other players' hands in `view` with the most likely world.
  void fill(State& view) const;
  // The most likely worlds (at most `maxWorlds`, stopping once they cover `mass` of the
  // probability), each as a copy of `view` with the other players' hands filled in; the weights
  // are renormalised to sum to 1.
  void views(const State& view, int maxWorlds, double mass, std::vector<std::pair<State, double>>& out) const;
  int worldCount() const { return (int)worlds_.size(); }
  // Probability of the most likely world.
  double topProbability() const;
  // Probability the tracker assigns to the true hands in `s` (for testing).
  double probabilityOf(const State& s) const;

 private:
  struct World {
    uint8_t res[MAXP][5];
    double w;
  };
  bool knows(const State& s, int p) const;
  void finish(std::vector<World>& next, const State& after);
  void rebuild(const State& after);

  int observer_ = 0;
  std::vector<World> worlds_;
  static constexpr size_t MAX_WORLDS = 256;
};

}  // namespace catanai
