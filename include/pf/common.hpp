// Timing helpers and the two loop-partitioning primitives used everywhere.
#pragma once
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace pf {

inline double wall_time() {
#ifdef _OPENMP
  return omp_get_wtime();
#else
  using clock = std::chrono::steady_clock;
  return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
#endif
}

inline int max_threads() {
#ifdef _OPENMP
  return omp_get_max_threads();
#else
  return 1;
#endif
}

inline int thread_id() {
#ifdef _OPENMP
  return omp_get_thread_num();
#else
  return 0;
#endif
}

inline int num_threads() {
#ifdef _OPENMP
  return omp_get_num_threads();
#else
  return 1;
#endif
}

// Loop over [0, n). par=true  -> `omp parallel for schedule(static)`;
//                   par=false -> plain serial loop (no OpenMP runtime call),
// so the sequential baseline carries no parallel-region overhead.
template <class F>
inline void pfor(bool par, std::size_t n, F&& body) {
  if (par) {
    const std::ptrdiff_t m = static_cast<std::ptrdiff_t>(n);
#pragma omp parallel for schedule(static)
    for (std::ptrdiff_t i = 0; i < m; ++i) body(static_cast<std::size_t>(i));
  } else {
    for (std::size_t i = 0; i < n; ++i) body(i);
  }
}

// max_q T_q / mean_q T_q over the first `used` entries of `busy`.
inline double imbalance_ratio(const std::vector<double>& busy, int used) {
  double mx = 0.0, sum = 0.0;
  for (int q = 0; q < used; ++q) {
    mx = std::max(mx, busy[static_cast<std::size_t>(q)]);
    sum += busy[static_cast<std::size_t>(q)];
  }
  return sum > 0.0 ? mx / (sum / used) : 1.0;
}

// Parallel region in which thread q of p processes one contiguous block
// [n*q/p, n*(q+1)/p) (same partition as schedule(static)) and records its own
// busy time T_q. Returns the load-imbalance ratio  max_q T_q / mean_q T_q.
template <class F>
inline double timed_blocks(std::size_t n, F&& body) {
  const int P = max_threads();
  std::vector<double> busy(static_cast<std::size_t>(P), 0.0);
  int used = 1;
#pragma omp parallel
  {
    const int t = thread_id();
    const int nt = num_threads();
    if (t == 0) used = nt;
    const std::size_t b = n * static_cast<std::size_t>(t) / static_cast<std::size_t>(nt);
    const std::size_t e = n * static_cast<std::size_t>(t + 1) / static_cast<std::size_t>(nt);
    const double t0 = wall_time();
    body(b, e);
    busy[static_cast<std::size_t>(t)] = wall_time() - t0;
  }
  return imbalance_ratio(busy, used);
}

// Dynamic counterpart of timed_blocks: chunk c = 0..nchunks-1 is handed to
// whichever thread is free (`schedule(dynamic, 1)`), body(c) processes it.
// T_q runs from region entry until thread q finds no chunk left, so it also
// counts the cost of grabbing chunks. Returns max_q T_q / mean_q T_q.
template <class F>
inline double timed_dynamic(std::size_t nchunks, F&& body) {
  const int P = max_threads();
  std::vector<double> busy(static_cast<std::size_t>(P), 0.0);
  int used = 1;
  const std::ptrdiff_t m = static_cast<std::ptrdiff_t>(nchunks);
#pragma omp parallel
  {
    const int t = thread_id();
    if (t == 0) used = num_threads();
    const double t0 = wall_time();
#pragma omp for schedule(dynamic, 1) nowait
    for (std::ptrdiff_t c = 0; c < m; ++c) body(static_cast<std::size_t>(c));
    busy[static_cast<std::size_t>(t)] = wall_time() - t0;
  }
  return imbalance_ratio(busy, used);
}

}  // namespace pf
