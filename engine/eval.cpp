#include "eval.h"

#include <cstdlib>
#include <immintrin.h>

#include <cmath>
#include <cstdio>
#include <map>
#include <mutex>

namespace catanai {

void terminalValue(const State& s, float* out) {
  int np = s.numPlayers;
  for (int i = 0; i < MAXP; ++i) out[i] = 0.0f;
  if (s.winner == NONE) {
    for (int i = 0; i < np; ++i) out[i] = 1.0f / np;
  } else {
    out[s.winner] = 1.0f;
  }
}

// ---------------------------------------------------------------- network

bool Net::load(const std::string& path, std::string* err) {
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) {
    if (err) *err = "cannot open " + path;
    return false;
  }
  int32_t hdr[5];
  if (fread(hdr, 4, 5, f) != 5 || hdr[0] != 0x314E4E43) {  // "CNN1"
    if (err) *err = "bad header in " + path;
    fclose(f);
    return false;
  }
  F = hdr[1];
  H1 = hdr[2];
  H2 = hdr[3];
  O = hdr[4];
  const int fileF = F;
  if (F == OFF_DICE || F == OFF_ROAD) F = NFEAT;  // made before inputs added at the end: zero weights there
  if (F != NFEAT || O != MAXP) {
    if (err) *err = "net shape mismatch: F=" + std::to_string(F) + " expected " + std::to_string(NFEAT);
    fclose(f);
    return false;
  }
  auto rd = [&](std::vector<float>& v, size_t n) {
    v.resize(n);
    return fread(v.data(), 4, n, f) == n;
  };
  bool ok = rd(W1, (size_t)fileF * H1) && rd(b1, H1) && rd(W2, (size_t)H2 * H1) && rd(b2, H2) && rd(W3, (size_t)O * H2) &&
            rd(b3, O);
  fclose(f);
  if (!ok && err) *err = "truncated net file " + path;
  if (ok) {
    W1.resize((size_t)F * H1, 0.0f);
    W2T.assign((size_t)H1 * H2, 0.0f);
    for (int i = 0; i < H2; ++i)
      for (int j = 0; j < H1; ++j) W2T[(size_t)j * H2 + i] = W2[(size_t)i * H1 + j];
  }
  return ok;
}

template <int N1, int N2>
static void forwardT(const Net& n, const uint16_t* idx, const float* val, int nnz, float* logits) {
  alignas(32) float h1[N1];
  alignas(32) float h2[N2];
  const float* __restrict W1 = n.W1.data();
  for (int j = 0; j < N1; ++j) h1[j] = n.b1[j];
  for (int k = 0; k < nnz; ++k) {
    const float* __restrict row = W1 + (size_t)idx[k] * N1;
    const float v = val[k];
    for (int j = 0; j < N1; ++j) h1[j] += v * row[j];
  }
  for (int j = 0; j < N1; ++j) h1[j] = h1[j] > 0.0f ? h1[j] : 0.0f;
  const float* __restrict W2 = n.W2.data();
  for (int i = 0; i < N2; ++i) {
    const float* __restrict row = W2 + (size_t)i * N1;
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int j = 0; j < N1; j += 8)
      for (int u = 0; u < 8; ++u) acc[u] += row[j + u] * h1[j + u];
    float a = n.b2[i];
    for (int u = 0; u < 8; ++u) a += acc[u];
    h2[i] = a > 0.0f ? a : 0.0f;
  }
  for (int o = 0; o < n.O; ++o) {
    const float* row = &n.W3[(size_t)o * N2];
    float a = n.b3[o];
    for (int i = 0; i < N2; ++i) a += row[i] * h2[i];
    logits[o] = a;
  }
}

static void forwardGeneric(const Net& n, const uint16_t* idx, const float* val, int nnz, float* logits) {
  std::vector<float> h1(n.b1), h2(n.H2);
  for (int k = 0; k < nnz; ++k) {
    const float* row = &n.W1[(size_t)idx[k] * n.H1];
    for (int j = 0; j < n.H1; ++j) h1[j] += val[k] * row[j];
  }
  for (auto& x : h1) x = x > 0.0f ? x : 0.0f;
  for (int i = 0; i < n.H2; ++i) {
    float a = n.b2[i];
    for (int j = 0; j < n.H1; ++j) a += n.W2[(size_t)i * n.H1 + j] * h1[j];
    h2[i] = a > 0.0f ? a : 0.0f;
  }
  for (int o = 0; o < n.O; ++o) {
    float a = n.b3[o];
    for (int i = 0; i < n.H2; ++i) a += n.W3[(size_t)o * n.H2 + i] * h2[i];
    logits[o] = a;
  }
}

void Net::forward(const uint16_t* idx, const float* val, int nnz, float* logits) const {
  if (H1 == 256 && H2 == 64) return forwardT<256, 64>(*this, idx, val, nnz, logits);
  if (H1 == 512 && H2 == 64) return forwardT<512, 64>(*this, idx, val, nnz, logits);
  if (H1 == 512 && H2 == 128) return forwardT<512, 128>(*this, idx, val, nnz, logits);
  if (H1 == 128 && H2 == 32) return forwardT<128, 32>(*this, idx, val, nnz, logits);
  forwardGeneric(*this, idx, val, nnz, logits);
}

// Second layer from the first layer's sums: only units the ReLU leaves active add anything, and
// each adds its weight column to all outputs at once (independent accumulators, no long sums).
template <int N2>
static void layer2T(const float* __restrict acc, int H1, const float* __restrict W2T, const float* __restrict b2,
                    float* __restrict h2) {
  int act[1024], na = 0;
  for (int j = 0; j < H1; ++j) {
    act[na] = j;
    na += acc[j] > 0.0f;
  }
#if defined(__AVX2__) && defined(__FMA__)
  constexpr int V = N2 / 8;
  __m256 sum[V];
  for (int v = 0; v < V; ++v) sum[v] = _mm256_loadu_ps(b2 + 8 * v);
  for (int k = 0; k < na; ++k) {
    const int j = act[k];
    const __m256 x = _mm256_set1_ps(acc[j]);
    const float* col = W2T + (size_t)j * N2;
    for (int v = 0; v < V; ++v) sum[v] = _mm256_fmadd_ps(x, _mm256_loadu_ps(col + 8 * v), sum[v]);
  }
  const __m256 zero = _mm256_setzero_ps();
  for (int v = 0; v < V; ++v) _mm256_storeu_ps(h2 + 8 * v, _mm256_max_ps(sum[v], zero));
#else
  float sum[N2];
  for (int i = 0; i < N2; ++i) sum[i] = b2[i];
  for (int k = 0; k < na; ++k) {
    const int j = act[k];
    const float x = acc[j];
    const float* col = W2T + (size_t)j * N2;
    for (int i = 0; i < N2; ++i) sum[i] += x * col[i];
  }
  for (int i = 0; i < N2; ++i) h2[i] = sum[i] > 0.0f ? sum[i] : 0.0f;
#endif
}

void Net::forwardFromAcc(const float* acc, float* logits) const {
  alignas(32) float h2[256];
  if (H2 == 64 && H1 <= 1024) layer2T<64>(acc, H1, W2T.data(), b2.data(), h2);
  else if (H2 == 128 && H1 <= 1024) layer2T<128>(acc, H1, W2T.data(), b2.data(), h2);
  else if (H2 == 32 && H1 <= 1024) layer2T<32>(acc, H1, W2T.data(), b2.data(), h2);
  else {
    alignas(32) float h1[1024];
    for (int j = 0; j < H1; ++j) h1[j] = acc[j] > 0.0f ? acc[j] : 0.0f;
    for (int i = 0; i < H2; ++i) {
      const float* __restrict row = &W2[(size_t)i * H1];
      float a = b2[i];
      for (int j = 0; j < H1; ++j) a += row[j] * h1[j];
      h2[i] = a > 0.0f ? a : 0.0f;
    }
  }
  for (int o = 0; o < O; ++o) {
    const float* row = &W3[(size_t)o * H2];
    float a = b3[o];
    for (int i = 0; i < H2; ++i) a += row[i] * h2[i];
    logits[o] = a;
  }
}

NetEvaluator::NetEvaluator(std::shared_ptr<const Net> net, std::string label)
    : net_(std::move(net)), label_(std::move(label)) {
  prevVal_.assign(NFEAT, 0.0f);
  mark_.assign(NFEAT, 0);
  acc_.assign(net_->H1, 0.0f);
}

static inline void addRow(float* __restrict acc, const float* __restrict row, float v, int n) {
  for (int j = 0; j < n; ++j) acc[j] += v * row[j];
}

void NetEvaluator::evaluate(const State& s, int persp, float* out) {
  ++calls;
  if (s.phase == PH_OVER) {
    terminalValue(s, out);
    return;
  }
  uint16_t idx[MAX_NNZ];
  float val[MAX_NNZ];
  FeatBoard board;
  int nnz = extractFeatures(s, persp, 0, idx, val, &board);
  const Net& net = *net_;
  const int H = net.H1;
  float* acc = acc_.data();
  // the same board block as last time: its entries are identical, so only the rest is compared
  const int from = (board.tag && board.tag == prevBoard_.tag) ? board.boardN : 0;
  const int prevFrom = from ? prevBoard_.boardN : 0;
  const int prevN = (int)prevIdx_.size();
  // count how many first-layer rows a delta update would touch
  int changes = 0;
  if (accValid_ && sinceFull_ < 256) {
    ++stamp_;
    if (stamp_ == 0) {
      std::fill(mark_.begin(), mark_.end(), 0);
      stamp_ = 1;
    }
    // (board and hand features never share an index, so the board block needs no marks)
    for (int k = from; k < nnz; ++k) {
      mark_[idx[k]] = stamp_;
      if (val[k] != prevVal_[idx[k]]) ++changes;
    }
    for (int k = prevFrom; k < prevN; ++k)
      if (mark_[prevIdx_[k]] != stamp_) ++changes;
  }
  if (!accValid_ || sinceFull_ >= 256 || changes * 2 > nnz) {
    for (int j = 0; j < H; ++j) acc[j] = net.b1[j];
    for (int k = 0; k < nnz; ++k) addRow(acc, &net.W1[(size_t)idx[k] * H], val[k], H);
    sinceFull_ = 0;
    accValid_ = true;
  } else {
    for (int k = from; k < nnz; ++k) {
      float d = val[k] - prevVal_[idx[k]];
      if (d != 0.0f) addRow(acc, &net.W1[(size_t)idx[k] * H], d, H);
    }
    for (int k = prevFrom; k < prevN; ++k) {
      const uint16_t i = prevIdx_[k];
      if (mark_[i] != stamp_) addRow(acc, &net.W1[(size_t)i * H], -prevVal_[i], H);
    }
    ++sinceFull_;
  }
  for (int k = prevFrom; k < prevN; ++k) prevVal_[prevIdx_[k]] = 0.0f;
  prevIdx_.resize(from);
  prevIdx_.insert(prevIdx_.end(), idx + from, idx + nnz);
  for (int k = from; k < nnz; ++k) prevVal_[idx[k]] = val[k];
  prevBoard_ = board;
  float logits[MAXP];
  net.forwardFromAcc(acc, logits);
  int np = s.numPlayers;
  float mx = -1e30f;
  for (int k = 0; k < np; ++k) mx = std::max(mx, logits[k]);
  float sum = 0.0f, e[MAXP];
  for (int k = 0; k < np; ++k) {
    e[k] = std::exp(logits[k] - mx);
    sum += e[k];
  }
  for (int i = 0; i < MAXP; ++i) out[i] = 0.0f;
  for (int k = 0; k < np; ++k) out[(persp + k) % np] = e[k] / sum;
}

// ---------------------------------------------------------------- cache

CachedEvaluator::CachedEvaluator(std::unique_ptr<Evaluator> inner, int bits)
    : inner_(std::move(inner)), table_((size_t)1 << bits), mask_(((uint64_t)1 << bits) - 1) {
  for (auto& e : table_) e.key = 0;
}

void CachedEvaluator::evaluate(const State& s, int persp, float* out) {
  ++calls;
  uint64_t key = (hashState(s) ^ ((uint64_t)(persp + 1) * 0xD6E8FEB86659FD93ULL)) | 1;
  Entry& e = table_[key & mask_];
  if (e.key == key) {
    for (int i = 0; i < MAXP; ++i) out[i] = e.v[i];
    return;
  }
  inner_->evaluate(s, persp, out);
  e.key = key;
  for (int i = 0; i < MAXP; ++i) e.v[i] = out[i];
}

// ---------------------------------------------------------------- heuristic

void HeuristicEvaluator::evaluate(const State& s, int persp, float* out) {
  ++calls;
  if (s.phase == PH_OVER) {
    terminalValue(s, out);
    return;
  }
  const int np = s.numPlayers;
  PlayerStats st[MAXP];
  computeStats(s, st);
  int unseen[5];
  unseenDev(s, persp, unseen);
  int ut = unseen[0] + unseen[1] + unseen[2] + unseen[3] + unseen[4];
  float pVP = ut ? (float)unseen[VPCARD] / ut : 0.0f;
  const float resW[5] = {1.0f, 1.0f, 0.75f, 1.1f, 1.05f};
  float score[MAXP];
  for (int p = 0; p < np; ++p) {
    const Player& P = s.pl[p];
    const PlayerStats& S = st[p];
    bool known = (p == persp) || (s.teamMode && sameTeam(s, p, persp));
    float vp = known ? (float)totalVP(s, p) : publicVP(s, p) + P.devCount * pVP;
    float prod = 0.0f;
    for (int r = 0; r < 5; ++r) prod += resW[r] * std::min(S.prod[r], 12.0f);
    float sc = 1.0f * vp;
    sc += 0.075f * prod;
    sc += 0.12f * S.distinct;
    if (P.portMask & 32) sc += 0.2f;
    for (int r = 0; r < 5; ++r)
      if (((P.portMask >> r) & 1) && S.prod[r] >= 4) sc += 0.15f + 0.02f * S.prod[r];
    if (P.settlements < MAX_SETTLE) {
      sc += 0.25f * std::min(S.connSpots, 2) + 0.025f * S.bestSpot + 0.05f * std::min(S.spotsNear, 4);
    }
    int hs = handSize(P);
    sc += 0.06f * std::min(hs, 7);
    if (hs > discardLimitOf(s)) sc -= 0.08f * (hs - discardLimitOf(s));
    sc += 0.3f * P.devCount;
    sc += 0.25f * std::min<int>(P.knights, 4);
    sc += 0.08f * std::min<int>(P.roadLen, 8);
    if (canAfford(P, COST_CITY) && P.settlements > 0) sc += 0.25f;
    if (canAfford(P, COST_SETTLE) && S.connSpots > 0) sc += 0.25f;
    if (canAfford(P, COST_DEV)) sc += 0.08f;
    sc -= 0.04f * S.blocked;
    score[p] = sc;
  }
  float mx = -1e30f;
  for (int p = 0; p < np; ++p) mx = std::max(mx, score[p]);
  float sum = 0.0f;
  for (int p = 0; p < np; ++p) {
    out[p] = std::exp(1.2f * (score[p] - mx));
    sum += out[p];
  }
  for (int p = 0; p < np; ++p) out[p] /= sum;
  for (int p = np; p < MAXP; ++p) out[p] = 0.0f;
}

void EnsembleEvaluator::evaluate(const State& s, int persp, float* out) {
  ++calls;
  float tmp[MAXP];
  for (int i = 0; i < MAXP; ++i) out[i] = 0.0f;
  int used = 0;
  // In a game with non-standard rules, members made for those rules vote alone if there are any.
  const bool var = variantRules(s);
  bool varParts = false;
  if (var)
    for (auto& p : parts_) varParts |= p.variant && p.players == s.numPlayers;
  for (int pass = 0; pass < 2 && !used; ++pass)
    for (auto& p : parts_) {
      bool fits = varParts ? (p.variant && p.players == s.numPlayers)
                           : !p.variant && (!p.players || (p.players == s.numPlayers && p.teams == (bool)s.teamMode));
      if (!fits && pass == 0) continue;  // second pass (nobody fits): everyone votes
      p.ev->evaluate(s, persp, tmp);
      for (int i = 0; i < MAXP; ++i) out[i] += tmp[i];
      ++used;
    }
  for (int i = 0; i < MAXP; ++i) out[i] /= (float)used;
}

std::string EnsembleEvaluator::name() const {
  std::string n;
  for (auto& p : parts_)
    n += (n.empty() ? "" : "+") + p.ev->name() +
         (p.players ? "@" + std::to_string(p.players) + (p.teams ? "t" : "") + (p.variant ? "v" : "") : std::string());
  return n;
}

void SymmetricEvaluator::evaluate(const State& s, int persp, float* out) {
  ++calls;
  const int np = s.numPlayers;
  if (players_ && np != players_) {
    inner_->evaluate(s, persp, out);
    return;
  }
  float acc[MAXP] = {0, 0, 0, 0}, one[MAXP];
  for (int p = 0; p < np; ++p) {
    inner_->evaluate(s, p, one);
    for (int i = 0; i < MAXP; ++i) acc[i] += one[i];
  }
  for (int i = 0; i < MAXP; ++i) out[i] = acc[i] / np;
}

std::unique_ptr<Evaluator> makePlayEvaluator(const std::string& spec, std::string* err) {
  if (spec.rfind("sym", 0) == 0 || spec == "heuristic" || spec == "h") return makeEvaluator(spec, err);
  return makeEvaluator("sym2:" + spec, err);
}

std::unique_ptr<Evaluator> makeEvaluator(const std::string& spec, std::string* err) {
  if (spec == "heuristic" || spec == "h") return std::make_unique<HeuristicEvaluator>();
  if (spec.rfind("sym:", 0) == 0 || spec.rfind("sym2:", 0) == 0) {
    const bool two = spec[3] == '2';
    auto inner = makeEvaluator(spec.substr(two ? 5 : 4), err);
    if (!inner) return nullptr;
    return std::make_unique<SymmetricEvaluator>(std::move(inner), two ? 2 : 0);
  }
  if (spec.find('+') != std::string::npos) {
    std::vector<EnsembleEvaluator::Part> parts;
    size_t start = 0;
    while (start <= spec.size()) {
      size_t end = spec.find('+', start);
      if (end == std::string::npos) end = spec.size();
      std::string one = spec.substr(start, end - start);
      EnsembleEvaluator::Part part;
      size_t at = one.rfind('@');
      if (at != std::string::npos) {
        std::string mode = one.substr(at + 1);
        one = one.substr(0, at);
        part.teams = mode.find('t') != std::string::npos;
        part.variant = mode.find('v') != std::string::npos;
        part.players = std::atoi(mode.c_str());
        if (part.players < 2 || part.players > MAXP) {
          if (err) *err = "bad game type in " + spec;
          return nullptr;
        }
      }
      part.ev = makeEvaluator(one, err);
      if (!part.ev) return nullptr;
      parts.push_back(std::move(part));
      start = end + 1;
    }
    return std::make_unique<EnsembleEvaluator>(std::move(parts));
  }
  // cache loaded nets so threads share weights
  static std::mutex mu;
  static std::map<std::string, std::shared_ptr<const Net>> cache;
  std::shared_ptr<const Net> net;
  {
    std::lock_guard<std::mutex> lk(mu);
    auto it = cache.find(spec);
    if (it != cache.end()) net = it->second;
  }
  if (!net) {
    auto n = std::make_shared<Net>();
    if (!n->load(spec, err)) return nullptr;
    net = n;
    std::lock_guard<std::mutex> lk(mu);
    cache[spec] = net;
  }
  std::string label = spec;
  size_t slash = label.find_last_of("/\\");
  if (slash != std::string::npos) label = label.substr(slash + 1);
  return std::make_unique<NetEvaluator>(net, label);
}

}  // namespace catanai
