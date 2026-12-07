#include "pf/resample.hpp"

#include <algorithm>

#include "pf/common.hpp"

namespace pf {

// ---------------------------------------------------------------- CDF scan
void scan_seq(const double* w, double* C, std::size_t N) {
  if (N == 0) return;
  double s = 0.0;
  for (std::size_t i = 0; i < N; ++i) {
    s += w[i];
    C[i] = s;
  }
  C[N - 1] = 1.0;  // absorb rounding error
}

void scan_par(const double* w, double* C, std::size_t N) {
  if (N == 0) return;
  std::vector<double> offs(static_cast<std::size_t>(max_threads()) + 1, 0.0);
#pragma omp parallel
  {
    const std::size_t t = static_cast<std::size_t>(thread_id());
    const std::size_t nt = static_cast<std::size_t>(num_threads());
    const std::size_t b = N * t / nt, e = N * (t + 1) / nt;
    // Phase 1: each thread scans its own contiguous block.
    double s = 0.0;
    for (std::size_t i = b; i < e; ++i) {
      s += w[i];
      C[i] = s;
    }
    offs[t + 1] = s;
#pragma omp barrier
    // Phase 2: scan of the p block totals (tiny, done by one thread).
#pragma omp single
    {
      for (std::size_t q = 1; q <= nt; ++q) offs[q] += offs[q - 1];
    }  // implicit barrier
    // Phase 3: add block offsets in parallel.
    const double off = offs[t];
    if (off != 0.0)
      for (std::size_t i = b; i < e; ++i) C[i] += off;
  }
  C[N - 1] = 1.0;
}

// --------------------------------------------------------- sample points
void samples_multinomial(bool par, const CounterRNG& rng, double* u, std::size_t N) {
  pfor(par, N, [=](std::size_t k) { u[k] = rng.uniform(k, 0); });
}

void samples_systematic(bool par, const CounterRNG& rng, double* u, std::size_t N) {
  const double U = rng.uniform(0, 0);
  const double invN = 1.0 / static_cast<double>(N);
  pfor(par, N, [=](std::size_t k) { u[k] = (static_cast<double>(k) + U) * invN; });
}

// -------------------------------------------------------- ancestor lookup
static inline std::int32_t find_ancestor(const double* C, std::size_t N, double u) {
  const std::size_t i = static_cast<std::size_t>(std::upper_bound(C, C + N, u) - C);
  return static_cast<std::int32_t>(i < N ? i : N - 1);
}

// L1: independent binary search per output, O(N log N) work.
double lookup_L1(bool par, const double* C, const double* u, std::int32_t* a, std::size_t N) {
  auto body = [=](std::size_t kb, std::size_t ke) {
    for (std::size_t k = kb; k < ke; ++k) a[k] = find_ancestor(C, N, u[k]);
  };
  if (!par) {
    body(0, N);
    return 1.0;
  }
  return timed_blocks(N, body);
}

// L2: serial merge walk for sorted u, O(N) work (Hol et al. 2006).
double lookup_L2(const double* C, const double* u, std::int32_t* a, std::size_t N) {
  std::size_t i = 0;
  for (std::size_t k = 0; k < N; ++k) {
    while (i + 1 < N && C[i] <= u[k]) ++i;
    a[k] = static_cast<std::int32_t>(i);
  }
  return 1.0;
}

// L3: parallel merge walk, O(N + p log N) work. Each thread binary-searches the
// ancestor of its first sample, then walks forward. Walk length per thread
// depends on how the weight mass is distributed -> possible load imbalance.
double lookup_L3(const double* C, const double* u, std::int32_t* a, std::size_t N) {
  return timed_blocks(N, [=](std::size_t kb, std::size_t ke) {
    if (kb >= ke) return;
    std::size_t i = static_cast<std::size_t>(find_ancestor(C, N, u[kb]));
    for (std::size_t k = kb; k < ke; ++k) {
      while (i + 1 < N && C[i] <= u[k]) ++i;
      a[k] = static_cast<std::int32_t>(i);
    }
  });
}

// L3d: same per-block work as L3 (one binary search, then the merge walk), but
// on chunks_per_thread * p smaller blocks scheduled dynamically. A block that
// contains a long walk still costs its walk, but the other threads take over
// the remaining blocks meanwhile. Also adapts to threads that run slower
// (e.g. two hyper-threads sharing one core), which no static split can.
double lookup_L3d(const double* C, const double* u, std::int32_t* a, std::size_t N,
                  int chunks_per_thread) {
  const std::size_t nchunk = static_cast<std::size_t>(std::max(1, chunks_per_thread)) *
                             static_cast<std::size_t>(max_threads());
  return timed_dynamic(nchunk, [=](std::size_t c) {
    const std::size_t kb = N * c / nchunk, ke = N * (c + 1) / nchunk;
    if (kb >= ke) return;
    std::size_t i = static_cast<std::size_t>(find_ancestor(C, N, u[kb]));
    for (std::size_t k = kb; k < ke; ++k) {
      while (i + 1 < N && C[i] <= u[k]) ++i;
      a[k] = static_cast<std::int32_t>(i);
    }
  });
}

// L4: Merge Path (Green et al. 2012; Odeh et al. 2012). The L2 loop is a merge
// of the advance items C[0..N-2] (taken when C[i] <= u[k]) and the write items
// u[0..N-1]: exactly 2N-1 steps from state (i,k) = (0,0) to (N-1,N), counting
// the final advances of i after the last write. After d steps the state lies on
// the diagonal i + k = d, and k is the largest value with u[k-1] < C[d-k]
// (write k-1 happened before advancing past C[d-k]); that predicate is true
// then false along the diagonal, so it is found by binary search. Each thread
// takes an equal range of steps [db, de), so the walk itself is balanced.
double lookup_L4(const double* C, const double* u, std::int32_t* a, std::size_t N) {
  if (N == 0) return 1.0;
  const std::size_t nC = N - 1;     // advances of i: C[0..N-2]
  const std::size_t total = nC + N;  // + N writes
  return timed_blocks(total, [=](std::size_t db, std::size_t de) {
    if (db >= de) return;
    // Starting state on diagonal db: largest k in [lo, hi] with u[k-1] < C[db-k].
    // i = db-k = nC means every advance is done (C[N-1] acts as +infinity).
    std::size_t lo = db > nC ? db - nC : 0, hi = std::min(db, N);
    while (lo < hi) {
      const std::size_t k = lo + (hi - lo + 1) / 2;  // k >= 1, db-k <= nC
      if (db - k >= nC || u[k - 1] < C[db - k]) lo = k;
      else hi = k - 1;
    }
    std::size_t k = lo, i = db - lo;
    for (std::size_t d = db; d < de; ++d) {
      if (k < N && (i + 1 >= N || C[i] > u[k])) {
        a[k] = static_cast<std::int32_t>(i);  // write step
        ++k;
      } else {
        ++i;  // advance step (also the trailing advances after the last write)
      }
    }
  });
}

// ------------------------------------------------------------------ gather
double gather(bool par, const Particles& in, const std::int32_t* a, Particles& out) {
  const std::size_t N = in.size();
  const double *ix = in.x.data(), *iy = in.y.data(), *ivx = in.vx.data(), *ivy = in.vy.data();
  double *ox = out.x.data(), *oy = out.y.data(), *ovx = out.vx.data(), *ovy = out.vy.data();
  auto body = [=](std::size_t kb, std::size_t ke) {
    for (std::size_t k = kb; k < ke; ++k) {
      const std::size_t s = static_cast<std::size_t>(a[k]);
      ox[k] = ix[s];
      oy[k] = iy[s];
      ovx[k] = ivx[s];
      ovy[k] = ivy[s];
    }
  };
  if (!par) {
    body(0, N);
    return 1.0;
  }
  return timed_blocks(N, body);
}

}  // namespace pf
