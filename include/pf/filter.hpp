// Bootstrap particle filter (SIR) with per-stage timing.
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "pf/resample.hpp"
#include "pf/simulator.hpp"

namespace pf {

enum class Method { Multinomial, Systematic };
// L3d (dynamic chunks) and L4 (Merge Path) are load-balanced forms of L3.
enum class Lookup { L1, L2, L3, L3d, L4 };
enum class ScanKind { Seq, Par };
enum class Policy { ESS, Always };

const char* to_string(Method m);
const char* to_string(Lookup l);
const char* to_string(ScanKind s);
const char* to_string(Policy p);

struct FilterConfig {
  std::size_t N = 10000;
  bool parallel = true;  // false = sequential baseline (no OpenMP regions at all)
  Method method = Method::Systematic;
  Lookup lookup = Lookup::L3;
  ScanKind scan = ScanKind::Par;
  Policy policy = Policy::ESS;
  double ess_ratio = 0.5;  // resample if N_eff < ess_ratio * N
  std::uint64_t seed = 1;
  double prior_pos_std = 5.0;
  double prior_vel_std = 0.5;
  // Process-noise std used by the filter's prediction (Q of Eq. 1).
  // < 0 -> use the scenario's recommendation (Scenario::q_pos / q_vel).
  double q_pos = -1.0, q_vel = -1.0;
  bool keep_trace = false;
};

// Fix invalid combinations; returns a human-readable note ("" if unchanged).
std::string sanitize(FilterConfig& fc);

struct StageTimes {
  double init = 0, predict = 0, weight = 0, normalize = 0;
  double scan = 0, sample = 0, lookup = 0, gather = 0;
  double resample() const { return scan + sample + lookup + gather; }
};

struct RunResult {
  StageTimes st;
  double total = 0;  // end-to-end wall time
  double rmse = 0;   // position RMSE over all steps
  double mean_ess = 0;
  int resample_count = 0;
  double imb_lookup = 1.0;  // mean imbalance ratio over resampling steps
  double imb_gather = 1.0;
  double q_pos = 0, q_vel = 0;  // process noise actually used by the filter
  std::vector<double> est_x, est_y, ess;  // filled if keep_trace
  std::vector<char> resampled;
};

// Individual stages (exposed for unit tests).
void init_particles(bool par, Particles& p, double* logw, double* w,
                    const SimConfig& sc, const FilterConfig& fc);
void predict(bool par, Particles& p, const SimConfig& sc, std::uint64_t seed, int t);
void weight(bool par, const Particles& p, const Scenario& s, int t, double* logw);

struct NormResult {
  double ess, ex, ey;
};
NormResult normalize(bool par, std::size_t N, double* logw, double* w,
                     const double* x, const double* y);

RunResult run_filter(const Scenario& s, const FilterConfig& fc);

}  // namespace pf
