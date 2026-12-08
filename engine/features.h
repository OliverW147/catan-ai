// Feature extraction for the value network. Features are computed from the
// point of view of one player ("perspective") and only use information that
// player can see: other players' dev card types are never read.
#pragma once
#include "core.h"

namespace catanai {

constexpr int HEX_F = 8;    // 6 resource one-hot, pips, robber
constexpr int VERT_F = 19;  // 4 settlement seats, 4 city seats, 6 port types, legal spot, 4 connected-legal seats
constexpr int EDGE_F = 4;   // road seat
constexpr int SEAT_F = 48;
constexpr int GLOB_F = 24;
constexpr int OFF_HEX = 0;
constexpr int OFF_VERT = OFF_HEX + NH * HEX_F;
constexpr int OFF_EDGE = OFF_VERT + NV * VERT_F;
constexpr int OFF_SEAT = OFF_EDGE + NE * EDGE_F;
constexpr int OFF_GLOB = OFF_SEAT + MAXP * SEAT_F;
constexpr int DICE_F = 34;  // balanced dice: odds of the next two players' rolls and deck mix against fair dice, depth
constexpr int OFF_DICE = OFF_GLOB + GLOB_F;  // nets made before the dice inputs have OFF_DICE inputs
// road potential per seat: longest road with 1 and 2 more roads, growth, roads that lengthen it
constexpr int ROAD_F = 4;
constexpr int OFF_ROAD = OFF_DICE + DICE_F;  // nets made before the road-potential inputs have OFF_ROAD inputs
constexpr int NFEAT = OFF_ROAD + MAXP * ROAD_F;
constexpr int MAX_NNZ = 768;

struct PlayerStats {
  float prod[5];     // expected pips per resource (cities count double), robber excluded
  float prodTotal;
  float blocked;     // pips lost to the robber
  int distinct;      // resource types produced
  int connSpots;     // legal settlement spots on the road network right now
  int bestSpot;      // best spot pips reachable with <= 2 new roads
  int spotsNear;     // legal spots reachable with <= 2 new roads
};

void computeStats(const State& s, PlayerStats st[MAXP]);
int spotPips(const State& s, int v);

// Where the board part of a feature list ends (the hex, corner and road features come first), and
// which cached board block it is: two lists with the same nonzero tag start with identical boardN
// entries (0 = not cached, no promise).
struct FeatBoard {
  int boardN = 0;
  uint64_t tag = 0;
};

// Writes sparse features (index, value) and returns their count (<= MAX_NNZ).
// sym selects one of the 12 board symmetries (0 = identity) for augmentation.
int extractFeatures(const State& s, int persp, int sym, uint16_t* idx, float* val, FeatBoard* board = nullptr);

}  // namespace catanai
