// On-disk training sample: a full game state plus the eventual winner.
// Perspective and board symmetry are chosen at training time.
#pragma once
#include "core.h"

namespace catanai {

struct Sample {
  State s;
  uint8_t winner;  // absolute player index or NONE
  uint8_t kind;    // 0 = position from a self-play game (TD target), 1 = rollout-labelled alternative
  uint8_t pad[6];
  // Training target per perspective: target[p][i] = probability that player i
  // wins, as a TD(lambda) blend of later evaluations (from p's view) and the result.
  float target[MAXP][MAXP];
};
static_assert(sizeof(Sample) % 8 == 0, "Sample must be a multiple of 8 bytes");

constexpr int32_t SAMPLE_MAGIC = 0x32505343;  // "CSP2"

}  // namespace catanai
