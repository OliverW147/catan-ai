#include "tracker.h"

#include <algorithm>

namespace catanai {

bool CardTracker::knows(const State& s, int p) const {
  return p == observer_ || (s.teamMode && sameTeam(s, p, observer_));
}

void CardTracker::reset(const State& s, int observer) {
  observer_ = observer;
  worlds_.clear();
  World w;
  memset(&w, 0, sizeof w);
  for (int p = 0; p < s.numPlayers; ++p) memcpy(w.res[p], s.pl[p].res, 5);
  w.w = 1.0;
  worlds_.push_back(w);
}

void CardTracker::observe(const State& b, const Action& a, const State& af, int actor) {
  if (worlds_.empty()) rebuild(b);
  const int np = b.numPlayers;
  std::vector<World> next;
  bool hiddenSteal = a.type == A_ROBBER && a.b != NONE && handSize(b.pl[a.b]) > 0 && !knows(b, actor) && !knows(b, a.b);
  if (hiddenSteal) {
    const int v = a.b, t = actor;
    const double hs = handSize(b.pl[v]);
    next.reserve(worlds_.size() * 5);
    for (const World& w : worlds_)
      for (int r = 0; r < 5; ++r) {
        if (!w.res[v][r]) continue;
        World n = w;
        n.res[v][r]--;
        n.res[t][r]++;
        n.w = w.w * w.res[v][r] / hs;
        next.push_back(n);
      }
  } else if (a.type == A_MONO) {
    // everyone hands over all cards of the named resource, publicly
    const int r = a.a;
    for (const World& w : worlds_) {
      World n = w;
      bool ok = true;
      int got = 0;
      for (int p = 0; p < np; ++p) {
        if (p == actor) continue;
        int given = b.pl[p].res[r] - af.pl[p].res[r];
        if (w.res[p][r] != given) ok = false;
        n.res[p][r] = 0;
        got += given;
      }
      n.res[actor][r] = (uint8_t)(n.res[actor][r] + got);
      if (ok) next.push_back(n);
    }
  } else {
    // every other resource change is public: apply it to each world
    int delta[MAXP][5];
    bool any = false;
    for (int p = 0; p < np; ++p)
      for (int r = 0; r < 5; ++r) {
        delta[p][r] = af.pl[p].res[r] - b.pl[p].res[r];
        any |= delta[p][r] != 0;
      }
    if (!any) return;
    next.reserve(worlds_.size());
    for (const World& w : worlds_) {
      World n = w;
      bool ok = true;
      for (int p = 0; p < np && ok; ++p)
        for (int r = 0; r < 5; ++r) {
          int x = n.res[p][r] + delta[p][r];
          if (x < 0) {
            ok = false;
            break;
          }
          n.res[p][r] = (uint8_t)x;
        }
      if (ok) next.push_back(n);
    }
  }
  finish(next, af);
}

void CardTracker::finish(std::vector<World>& next, const State& af) {
  const int np = af.numPlayers;
  // players whose hands we know are always exact
  for (World& w : next)
    for (int p = 0; p < np; ++p)
      if (knows(af, p)) memcpy(w.res[p], af.pl[p].res, 5);
  // merge identical worlds
  std::sort(next.begin(), next.end(),
            [](const World& x, const World& y) { return memcmp(x.res, y.res, sizeof x.res) < 0; });
  std::vector<World> merged;
  merged.reserve(next.size());
  for (const World& w : next) {
    if (w.w <= 0) continue;
    if (!merged.empty() && !memcmp(merged.back().res, w.res, sizeof w.res)) merged.back().w += w.w;
    else merged.push_back(w);
  }
  if (merged.empty()) {
    rebuild(af);
    return;
  }
  if (merged.size() > MAX_WORLDS) {
    std::partial_sort(merged.begin(), merged.begin() + MAX_WORLDS, merged.end(),
                      [](const World& x, const World& y) { return x.w > y.w; });
    merged.resize(MAX_WORLDS);
  }
  double tot = 0;
  for (const World& w : merged) tot += w.w;
  for (World& w : merged) w.w /= tot;
  worlds_.swap(merged);
}

// Fallback if every world was ruled out (only possible after capping):
// one world consistent with public hand sizes and resource totals.
void CardTracker::rebuild(const State& s) {
  const int np = s.numPlayers;
  World w;
  memset(&w, 0, sizeof w);
  int pool[5];
  for (int r = 0; r < 5; ++r) {
    pool[r] = 19 - s.bank[r];
    for (int p = 0; p < np; ++p)
      if (knows(s, p)) pool[r] -= s.pl[p].res[r];
  }
  for (int p = 0; p < np; ++p) {
    if (knows(s, p)) {
      memcpy(w.res[p], s.pl[p].res, 5);
      continue;
    }
    int need = handSize(s.pl[p]);
    for (int r = 0; r < 5 && need > 0; ++r) {
      int k = std::min(need, std::max(0, pool[r]));
      w.res[p][r] = (uint8_t)k;
      pool[r] -= k;
      need -= k;
    }
  }
  w.w = 1.0;
  worlds_.assign(1, w);
}

void CardTracker::fill(State& view) const {
  if (worlds_.empty()) return;
  const World* best = &worlds_[0];
  for (const World& w : worlds_)
    if (w.w > best->w) best = &w;
  for (int p = 0; p < view.numPlayers; ++p)
    if (!knows(view, p)) memcpy(view.pl[p].res, best->res[p], 5);
}

void CardTracker::views(const State& view, int maxWorlds, double mass,
                        std::vector<std::pair<State, double>>& out) const {
  out.clear();
  if (worlds_.empty()) return;
  std::vector<int> order(worlds_.size());
  double total = 0.0;
  for (size_t i = 0; i < worlds_.size(); ++i) order[i] = (int)i, total += worlds_[i].w;
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return worlds_[a].w > worlds_[b].w; });
  double got = 0.0;
  for (int i : order) {
    if ((int)out.size() >= maxWorlds || (got >= mass * total && !out.empty())) break;
    State v = view;
    for (int p = 0; p < v.numPlayers; ++p)
      if (!knows(v, p)) memcpy(v.pl[p].res, worlds_[i].res[p], 5);
    out.push_back({v, worlds_[i].w});
    got += worlds_[i].w;
  }
  for (auto& o : out) o.second /= got;
}

double CardTracker::topProbability() const {
  double m = 0;
  for (const World& w : worlds_) m = std::max(m, w.w);
  return m;
}

double CardTracker::probabilityOf(const State& s) const {
  for (const World& w : worlds_) {
    bool same = true;
    for (int p = 0; p < s.numPlayers && same; ++p) same = !memcmp(w.res[p], s.pl[p].res, 5);
    if (same) return w.w;
  }
  return 0.0;
}

}  // namespace catanai
