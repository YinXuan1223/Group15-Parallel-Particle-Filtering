// Resampling building blocks: CDF scan, sample generation, ancestor lookup
// (L1/L2/L3) and gather. Each is timed separately by the callers.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

#include "pf/rng.hpp"

namespace pf {

// Structure of arrays: x, y, vx, vy.
struct Particles {
  std::vector<double> x, y, vx, vy;
  void resize(std::size_t n) {
    x.resize(n);
    y.resize(n);
    vx.resize(n);
    vy.resize(n);
  }
  std::size_t size() const { return x.size(); }
};

// Inclusive CDF C_i = sum_{j<=i} w_j, then C_{N-1} = 1.
void scan_seq(const double* w, double* C, std::size_t N);
// Block-based parallel scan: local block scans, scan of block totals, add offsets.
void scan_par(const double* w, double* C, std::size_t N);

// N independent uniforms (unsorted).
void samples_multinomial(bool par, const CounterRNG& rng, double* u, std::size_t N);
// u_k = (k + U) / N with a single U ~ U(0,1)  (sorted).
void samples_systematic(bool par, const CounterRNG& rng, double* u, std::size_t N);

// a_k = min{ i : C_i > u_k }.
// Functions returning double return the load-imbalance ratio (1.0 if serial).
double lookup_L1(bool par, const double* C, const double* u, std::int32_t* a, std::size_t N);
double lookup_L2(const double* C, const double* u, std::int32_t* a, std::size_t N);  // serial merge walk
double lookup_L3(const double* C, const double* u, std::int32_t* a, std::size_t N);  // parallel merge walk
// L3d: L3 cut into chunks_per_thread * p chunks handed out dynamically, so a
// thread stuck on a long walk does not hold up the others' remaining work.
double lookup_L3d(const double* C, const double* u, std::int32_t* a, std::size_t N,
                  int chunks_per_thread = 16);
// L4: Merge Path. The L2 walk is 2N-1 steps (N-1 advances of i, N writes of a[k]);
// each thread takes an equal share of the STEPS, starting at the point a binary
// search on its diagonal finds, so the work is balanced whatever the weights.
double lookup_L4(const double* C, const double* u, std::int32_t* a, std::size_t N);

// out[k] = in[a_k]  (separate output buffer; caller swaps).
double gather(bool par, const Particles& in, const std::int32_t* a, Particles& out);

}  // namespace pf
