// C interface used by the Python trainer (via ctypes) to turn stored samples
// into network inputs with exactly the same code the engine uses at play time.
#include <thread>
#include <vector>

#include "features.h"
#include "sample.h"

using namespace catanai;

#define EXPORT extern "C" __declspec(dllexport)

EXPORT int cat_feature_count() { return NFEAT; }
EXPORT int cat_max_nnz() { return MAX_NNZ; }
EXPORT int cat_sample_size() { return (int)sizeof(Sample); }
EXPORT int cat_state_size() { return (int)sizeof(State); }

static void extractRange(const uint8_t* samples, int lo, int hi, uint64_t seed, int augment, int32_t* idx, float* val,
                         int32_t* target, uint8_t* mask, int32_t* perspOut, int32_t* nnzOut, float* soft,
                         uint8_t* kindOut) {
  uint16_t fi[MAX_NNZ];
  float fv[MAX_NNZ];
  for (int i = lo; i < hi; ++i) {
    Sample sm;
    memcpy(&sm, samples + (size_t)i * sizeof(Sample), sizeof(Sample));
    int np = sm.s.numPlayers;
    Rng r(seed * 0x9E3779B97F4A7C15ULL + (uint64_t)i * 7919 + 1);
    int persp = (int)r.below(np);
    if (perspOut && perspOut[i] >= 0 && perspOut[i] < np) persp = perspOut[i];
    int sym = augment ? (int)r.below(12) : 0;
    int n = extractFeatures(sm.s, persp, sym, fi, fv);
    int32_t* ii = idx + (size_t)i * MAX_NNZ;
    float* vv = val + (size_t)i * MAX_NNZ;
    for (int k = 0; k < n; ++k) {
      ii[k] = fi[k];
      vv[k] = fv[k];
    }
    for (int k = n; k < MAX_NNZ; ++k) {
      ii[k] = NFEAT;  // padding row
      vv[k] = 0.0f;
    }
    if (sm.winner == NONE) {
      target[i] = -1;
    } else {
      target[i] = (sm.winner - persp + np) % np;
    }
    for (int k = 0; k < MAXP; ++k) mask[(size_t)i * MAXP + k] = k < np ? 1 : 0;
    if (soft)
      for (int k = 0; k < MAXP; ++k) soft[(size_t)i * MAXP + k] = k < np ? sm.target[persp][(persp + k) % np] : 0.0f;
    if (perspOut) perspOut[i] = persp;
    if (nnzOut) nnzOut[i] = n;
    if (kindOut) kindOut[i] = sm.kind;
  }
}

// samples: n * sizeof(Sample) bytes. idx/val: n * MAX_NNZ. target: n. mask: n * 4.
// persp (optional, may be null): in: forced perspective or -1; out: perspective used.
// nnz (optional): number of real (non-padding) features per sample.
// soft (optional): n * 4 TD(lambda) target probabilities in relative seat order.
// kind (optional): n sample kinds (0 = game position, 1 = rollout-labelled alternative).
EXPORT void cat_extract(const uint8_t* samples, int n, uint64_t seed, int augment, int nthreads, int32_t* idx,
                        float* val, int32_t* target, uint8_t* mask, int32_t* persp, int32_t* nnz,
                        float* soft, uint8_t* kind) {
  if (nthreads <= 1 || n < 256) {
    extractRange(samples, 0, n, seed, augment, idx, val, target, mask, persp, nnz, soft, kind);
    return;
  }
  std::vector<std::thread> th;
  int chunk = (n + nthreads - 1) / nthreads;
  for (int t = 0; t < nthreads; ++t) {
    int lo = t * chunk, hi = std::min(n, lo + chunk);
    if (lo >= hi) break;
    th.emplace_back(extractRange, samples, lo, hi, seed, augment, idx, val, target, mask, persp, nnz, soft, kind);
  }
  for (auto& x : th) x.join();
}
