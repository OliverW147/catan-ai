// Position evaluators. An evaluator returns a win probability for every
// player (absolute player indices), judged from one player's point of view.
#pragma once
#include <memory>
#include <string>
#include <vector>

#include "core.h"
#include "features.h"

namespace catanai {

struct Evaluator {
  virtual ~Evaluator() = default;
  // out[i] = probability that player i wins, for i < numPlayers.
  virtual void evaluate(const State& s, int persp, float* out) = 0;
  virtual std::string name() const = 0;
  long long calls = 0;
};

// Win probabilities for a finished game.
void terminalValue(const State& s, float* out);

// Small MLP: sparse input -> H1 (ReLU) -> H2 (ReLU) -> 4 logits (relative seats).
struct Net {
  int F = 0, H1 = 0, H2 = 0, O = 0;
  std::vector<float> W1;  // F x H1 (row per input feature)
  std::vector<float> b1, W2, b2, W3, b3;  // W2: H2 x H1, W3: O x H2
  std::vector<float> W2T;  // W2 transposed (H1 x H2): one column per first-layer unit, for the fast path
  bool load(const std::string& path, std::string* err = nullptr);
  void forward(const uint16_t* idx, const float* val, int nnz, float* logits) const;
  // Layers after the first, given the first layer's pre-activation sums.
  void forwardFromAcc(const float* acc, float* logits) const;
};

// Keeps the first-layer sums of the previous evaluation and updates them with
// only the features that changed (consecutive search positions are similar).
class NetEvaluator : public Evaluator {
 public:
  explicit NetEvaluator(std::shared_ptr<const Net> net, std::string label = "net");
  void evaluate(const State& s, int persp, float* out) override;
  std::string name() const override { return label_; }

 private:
  std::shared_ptr<const Net> net_;
  std::string label_;
  std::vector<float> prevVal_;  // dense copy of the previous feature vector
  std::vector<uint16_t> prevIdx_;
  std::vector<uint32_t> mark_;
  uint32_t stamp_ = 0;
  FeatBoard prevBoard_;  // board block of the previous feature list
  std::vector<float> acc_;
  bool accValid_ = false;
  int sinceFull_ = 0;
};

// Memoises another evaluator in a direct-mapped table keyed by a 64-bit hash
// of (state, perspective). Agents re-plan after every action, so the same
// positions are evaluated many times within a turn.
class CachedEvaluator : public Evaluator {
 public:
  explicit CachedEvaluator(std::unique_ptr<Evaluator> inner, int bits = 14);
  void evaluate(const State& s, int persp, float* out) override;
  std::string name() const override { return inner_->name(); }
  Evaluator* inner() { return inner_.get(); }

 private:
  struct Entry {
    uint64_t key;
    float v[MAXP];
  };
  std::unique_ptr<Evaluator> inner_;
  std::vector<Entry> table_;
  uint64_t mask_;
};

// The mean of another evaluator's judgements from every seat (spec "sym:<spec>"; "sym2:<spec>"
// only in 2-player games). A net's view of a position from one seat is kinder to that seat than
// the others' views are (trained on its own maximised estimates: about 10 points in 1v1, 2-3 with
// more players); averaging the seats cancels that out (1v1: +2.3 points against one view).
class SymmetricEvaluator : public Evaluator {
 public:
  SymmetricEvaluator(std::unique_ptr<Evaluator> inner, int players) : inner_(std::move(inner)), players_(players) {}
  void evaluate(const State& s, int persp, float* out) override;
  std::string name() const override { return (players_ ? "sym2:" : "sym:") + inner_->name(); }

 private:
  std::unique_ptr<Evaluator> inner_;
  int players_;  // 0 = every game type
};

// Mean of several evaluators' win probabilities (spec "a.net+b.net+..."): a prediction
// ensemble, which averages out each net's own errors.
// A member written "x.net@4" only takes part in 4-player games ("@3", "@2"; "@4t" = 2v2), so nets
// trained for one game type can join the ensemble in that type only.
class EnsembleEvaluator : public Evaluator {
 public:
  struct Part {
    std::unique_ptr<Evaluator> ev;
    int players = 0;  // 0 = every game type
    bool teams = false;
    bool variant = false;  // "v": only in games with the 1v1 variant rules
  };
  explicit EnsembleEvaluator(std::vector<Part> parts) : parts_(std::move(parts)) {}
  void evaluate(const State& s, int persp, float* out) override;
  std::string name() const override;

 private:
  std::vector<Part> parts_;
};

// Hand-written evaluator used to bootstrap training and as a fixed benchmark.
class HeuristicEvaluator : public Evaluator {
 public:
  void evaluate(const State& s, int persp, float* out) override;
  std::string name() const override { return "heuristic"; }
};

std::unique_ptr<Evaluator> makeEvaluator(const std::string& spec, std::string* err);
// What the game page and the table assistant play with: the spec, with the seats' views
// averaged in 2-player games (unless the spec already says how).
std::unique_ptr<Evaluator> makePlayEvaluator(const std::string& spec, std::string* err);

}  // namespace catanai
