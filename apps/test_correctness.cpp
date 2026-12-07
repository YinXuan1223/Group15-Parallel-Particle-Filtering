// Correctness checks: parallel variants vs. the sequential reference.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#include "pf/common.hpp"
#include "pf/filter.hpp"

using namespace pf;

static int g_fail = 0;
#define CHECK(cond, ...)                         \
  do {                                           \
    if (cond) {                                  \
      std::printf("  [PASS] ");                  \
    } else {                                     \
      std::printf("  [FAIL] ");                  \
      ++g_fail;                                  \
    }                                            \
    std::printf(__VA_ARGS__);                    \
    std::printf("\n");                           \
  } while (0)

static bool same(const std::vector<double>& a, const std::vector<double>& b) {
  return a.size() == b.size() && std::memcmp(a.data(), b.data(), a.size() * sizeof(double)) == 0;
}

int main() {
  std::printf("threads = %d\n", max_threads());
  const std::size_t N = 20000;
  SimConfig sc;
  sc.T = 60;
  sc.seed = 7;
  const Scenario scen = make_scenario(sc);
  FilterConfig fc;
  fc.N = N;
  fc.seed = 7;

  // 1. Prediction + weighting are bitwise identical (counter-based RNG).
  std::printf("[1] prediction & weighting\n");
  Particles p1, p2;
  p1.resize(N);
  p2.resize(N);
  std::vector<double> lw1(N), lw2(N), w1(N), w2(N);
  init_particles(false, p1, lw1.data(), w1.data(), sc, fc);
  init_particles(true, p2, lw2.data(), w2.data(), sc, fc);
  CHECK(same(p1.x, p2.x) && same(p1.vy, p2.vy), "init identical");
  for (int t = 0; t < 3; ++t) {
    predict(false, p1, sc, fc.seed, t);
    predict(true, p2, sc, fc.seed, t);
    weight(false, p1, scen, t, lw1.data());
    weight(true, p2, scen, t, lw2.data());
  }
  CHECK(same(p1.x, p2.x) && same(p1.y, p2.y) && same(p1.vx, p2.vx) && same(p1.vy, p2.vy),
        "predicted states bitwise identical");
  CHECK(same(lw1, lw2), "log-weights bitwise identical");

  // 2. Normalization agrees within tolerance (reduction order differs).
  std::printf("[2] normalization / ESS / estimate\n");
  const NormResult n1 = normalize(false, N, lw1.data(), w1.data(), p1.x.data(), p1.y.data());
  const NormResult n2 = normalize(true, N, lw2.data(), w2.data(), p2.x.data(), p2.y.data());
  double dw = 0.0;
  for (std::size_t i = 0; i < N; ++i) dw = std::max(dw, std::fabs(w1[i] - w2[i]));
  CHECK(std::fabs(n1.ess - n2.ess) <= 1e-9 * n1.ess, "ESS seq=%.6f par=%.6f", n1.ess, n2.ess);
  CHECK(std::fabs(n1.ex - n2.ex) < 1e-9 && std::fabs(n1.ey - n2.ey) < 1e-9,
        "estimate seq=(%.6f,%.6f) par=(%.6f,%.6f)", n1.ex, n1.ey, n2.ex, n2.ey);
  CHECK(dw < 1e-12, "max |w_seq - w_par| = %.3e", dw);

  // 3. Scan.
  std::printf("[3] prefix scan\n");
  std::vector<double> w(N), Cs(N), Cp(N);
  const CounterRNG rw(3, kBench, 0);
  double S = 0.0;
  for (std::size_t i = 0; i < N; ++i) S += (w[i] = rw.uniform(i, 0) + 1e-3);
  for (double& v : w) v /= S;
  scan_seq(w.data(), Cs.data(), N);
  scan_par(w.data(), Cp.data(), N);
  double dc = 0.0;
  for (std::size_t i = 0; i < N; ++i) dc = std::max(dc, std::fabs(Cs[i] - Cp[i]));
  CHECK(dc < 1e-12, "max |C_seq - C_par| = %.3e", dc);
  CHECK(Cs[N - 1] == 1.0 && Cp[N - 1] == 1.0, "C_{N-1} == 1");

  // 4. Lookups agree on the same CDF.
  std::printf("[4] ancestor lookup\n");
  std::vector<double> us(N), um(N);
  const CounterRNG rr(5, kResample, 0);
  samples_systematic(false, rr, us.data(), N);
  samples_multinomial(false, rr, um.data(), N);
  std::vector<std::int32_t> aL1s(N), aL1p(N), aL2(N), aL3(N), aM1(N), aM2(N);
  lookup_L1(false, Cs.data(), us.data(), aL1s.data(), N);
  lookup_L1(true, Cs.data(), us.data(), aL1p.data(), N);
  lookup_L2(Cs.data(), us.data(), aL2.data(), N);
  lookup_L3(Cs.data(), us.data(), aL3.data(), N);
  lookup_L1(false, Cs.data(), um.data(), aM1.data(), N);
  lookup_L1(true, Cs.data(), um.data(), aM2.data(), N);
  auto eq = [&](const std::vector<std::int32_t>& a, const std::vector<std::int32_t>& b) {
    return std::memcmp(a.data(), b.data(), N * sizeof(std::int32_t)) == 0;
  };
  CHECK(eq(aL1s, aL2) && eq(aL1p, aL2) && eq(aL3, aL2), "systematic: L1(seq/par) == L2 == L3");
  CHECK(eq(aM1, aM2), "multinomial: L1 seq == L1 par");

  // 4b. Load-balanced lookups (L3d: dynamic chunks, L4: Merge Path) == L2, on the
  // filter-like CDF above and on stress cases: tiny N (fewer outputs than
  // threads), weights with long near-zero runs, and exact ties u_k == C_i.
  std::printf("[4b] load-balanced lookups L3d / L4\n");
  {
    std::vector<std::int32_t> b(N);
    bool ok = true;
    for (int c : {1, 16, 1000}) {
      std::fill(b.begin(), b.end(), -1);
      lookup_L3d(Cs.data(), us.data(), b.data(), N, c);
      ok = ok && eq(b, aL2);
    }
    CHECK(ok, "systematic, N=%zu: L3d (1/16/1000 chunks per thread) == L2", N);
    std::fill(b.begin(), b.end(), -1);
    lookup_L4(Cs.data(), us.data(), b.data(), N);
    CHECK(eq(b, aL2), "systematic, N=%zu: L4 (Merge Path) == L2", N);
  }
  {
    // Returns the number of (N, shape) cases where L3d or L4 differ from L2.
    auto stress = [](std::size_t n, int shape, double U) {
      std::vector<double> ww(n), CC(n), uu(n);
      const CounterRNG rs(11, kBench, n * 8 + static_cast<std::size_t>(shape));
      const std::size_t m = std::max<std::size_t>(1, n / 100);
      for (std::size_t i = 0; i < n; ++i) {
        switch (shape) {
          case 0: ww[i] = 1.0; break;                                                   // uniform
          case 1: ww[i] = (i == n / 2) ? 1.0 : 1e-9; break;                              // one spike
          case 2: ww[i] = std::exp(-10.0 * static_cast<double>(i) / n); break;           // front-heavy
          case 3: ww[i] = i < m ? 0.37 / m : (i >= n - m ? 0.63 / m : 1e-12); break;     // gap
          default: ww[i] = rs.uniform(i, 0) < 0.3 ? 0.0 : rs.uniform(i, 1); break;      // zeros
        }
      }
      if (shape == 4) ww[0] += 1e-3;  // keep the total positive
      double tot = 0.0;
      for (double v : ww) tot += v;
      for (double& v : ww) v /= tot;
      scan_seq(ww.data(), CC.data(), n);
      for (std::size_t k = 0; k < n; ++k) uu[k] = (static_cast<double>(k) + U) / static_cast<double>(n);
      std::vector<std::int32_t> ref(n), b(n);
      lookup_L2(CC.data(), uu.data(), ref.data(), n);
      // Reset the output before every kernel, so an output a kernel forgets to
      // write cannot pass by keeping the previous kernel's (correct) value.
      auto fresh = [&] { std::fill(b.begin(), b.end(), -1); return b.data(); };
      bool ok = true;
      for (int c : {1, 3, 16}) {
        lookup_L3d(CC.data(), uu.data(), fresh(), n, c);
        ok = ok && ref == b;
      }
      lookup_L4(CC.data(), uu.data(), fresh(), n);
      ok = ok && ref == b;
      lookup_L3(CC.data(), uu.data(), fresh(), n);
      ok = ok && ref == b;
      return ok ? 0 : 1;
    };
    // The split points of L3 / L3d / L4 depend on the thread count, so the stress
    // and tie cases run under several thread counts regardless of OMP_NUM_THREADS.
    const int P0 = max_threads();
    auto set_threads = [](int p) {
#ifdef _OPENMP
      omp_set_num_threads(p);
#else
      (void)p;
#endif
    };
    const std::vector<int> tlist = {1, 2, 3, 4, 5, 6, 7, 8, 12, 16};
    int bad = 0, cases = 0;
    for (int p : tlist) {
      set_threads(p);
      for (std::size_t n : {1, 2, 3, 5, 7, 11, 13, 64, 100, 997, 4096, 100000})
        for (int shape = 0; shape < 5; ++shape)
          for (double U : {0.0, 0.5, 0.999}) {
            bad += stress(n, shape, U);
            ++cases;
          }
    }
    CHECK(bad == 0,
          "stress: L3, L3d, L4 == L2 in %d/%d cases (N=1..1e5, 5 weight shapes, 1-16 threads)",
          cases - bad, cases);

    // Exact ties: dyadic weights so that C_i and u_k = k/8 coincide exactly.
    const std::vector<double> wt = {0, 2.0 / 8, 0, 0, 3.0 / 8, 1.0 / 8, 0, 2.0 / 8};
    std::vector<double> Ct(8), ut(8);
    scan_seq(wt.data(), Ct.data(), 8);
    for (int k = 0; k < 8; ++k) ut[static_cast<std::size_t>(k)] = k / 8.0;
    const std::vector<std::int32_t> expect = {1, 1, 4, 4, 4, 5, 7, 7};  // min{i : C_i > u_k}
    std::vector<std::int32_t> r2(8), r3d(8), r4(8);
    lookup_L2(Ct.data(), ut.data(), r2.data(), 8);
    bool tie_ok = r2 == expect;
    for (int p = 1; p <= 15; ++p) {  // 15 = 2N-1 steps: every split diagonal is hit
      set_threads(p);
      std::fill(r3d.begin(), r3d.end(), -1);
      std::fill(r4.begin(), r4.end(), -1);
      lookup_L3d(Ct.data(), ut.data(), r3d.data(), 8, 1);
      lookup_L4(Ct.data(), ut.data(), r4.data(), 8);
      tie_ok = tie_ok && r3d == expect && r4 == expect;
    }
    set_threads(P0);
    CHECK(tie_ok, "exact ties u_k == C_i, 1-15 threads: L2 = L3d = L4 = {1,1,4,4,4,5,7,7}");
  }

  // 5. Systematic offspring counts lie in {floor(N w_i), ceil(N w_i)}.
  std::printf("[5] offspring counts\n");
  std::vector<int> cnt(N, 0);
  for (std::int32_t k : aL2) ++cnt[static_cast<std::size_t>(k)];
  int bad = 0;
  long total = 0;
  for (std::size_t i = 0; i < N; ++i) {
    const double nw = static_cast<double>(N) * w[i];
    total += cnt[i];
    if (cnt[i] < std::floor(nw - 1e-6) || cnt[i] > std::ceil(nw + 1e-6)) ++bad;
  }
  CHECK(total == static_cast<long>(N) && bad == 0, "sum=%ld, out-of-range counts=%d", total, bad);
  // Parallel-scan CDF may move a sample sitting on a CDF boundary to a neighbor.
  std::vector<std::int32_t> aP(N);
  lookup_L3(Cp.data(), us.data(), aP.data(), N);
  std::vector<int> cntP(N, 0);
  for (std::int32_t k : aP) ++cntP[static_cast<std::size_t>(k)];
  int diff = 0;
  for (std::size_t i = 0; i < N; ++i) diff += cnt[i] != cntP[i];
  CHECK(diff <= static_cast<int>(N / 1000) + 2, "offspring counts differing (seq vs par scan): %d", diff);

  // 6. End-to-end tracking accuracy.
  std::printf("[6] end-to-end filter\n");
  for (Method m : {Method::Systematic, Method::Multinomial}) {
    FilterConfig a = fc, b = fc;
    a.method = b.method = m;
    a.parallel = false;
    b.parallel = true;
    a.lookup = (m == Method::Systematic) ? Lookup::L2 : Lookup::L1;
    b.lookup = (m == Method::Systematic) ? Lookup::L3 : Lookup::L1;
    a.scan = ScanKind::Seq;
    b.scan = ScanKind::Par;
    const RunResult ra = run_filter(scen, a), rb = run_filter(scen, b);
    CHECK(ra.rmse < 1.5 && rb.rmse < 1.5 && std::fabs(ra.rmse - rb.rmse) < 0.25,
          "%s: RMSE seq=%.4f omp=%.4f (resamples %d/%d)", to_string(m), ra.rmse, rb.rmse,
          ra.resample_count, rb.resample_count);
  }
  {
    FilterConfig a = fc, b = fc;
    a.lookup = Lookup::L1;
    b.lookup = Lookup::L3;
    const RunResult ra = run_filter(scen, a), rb = run_filter(scen, b);
    // Not bitwise: OpenMP reductions combine thread partials in arrival order,
    // so two parallel runs may differ in the last bits of S and the CDF.
    CHECK(std::fabs(ra.rmse - rb.rmse) < 1e-6,
          "omp systematic: L1 vs L3 RMSE %.10f vs %.10f", ra.rmse, rb.rmse);
  }
  {
    FilterConfig a = fc, b = fc, c = fc;
    a.lookup = Lookup::L3;
    b.lookup = Lookup::L3d;
    c.lookup = Lookup::L4;
    const RunResult ra = run_filter(scen, a), rb = run_filter(scen, b), rc = run_filter(scen, c);
    CHECK(std::fabs(ra.rmse - rb.rmse) < 1e-6 && std::fabs(ra.rmse - rc.rmse) < 1e-6,
          "omp systematic: L3 / L3d / L4 RMSE %.10f / %.10f / %.10f", ra.rmse, rb.rmse, rc.rmse);
  }

  // 7. Other ground-truth shapes: geometry, and seq vs omp still agree.
  std::printf("[7] trajectories u / heart\n");
  for (Trajectory tr : {Trajectory::U, Trajectory::Heart}) {
    SimConfig c2 = sc;
    c2.traj = tr;
    const Scenario s2 = make_scenario(c2);
    const State& last = s2.truth.back();
    double vmin = 1e300, vmax = 0.0;
    for (const State& st : s2.truth) {
      const double v = std::hypot(st.vx, st.vy);
      vmin = std::min(vmin, v);
      vmax = std::max(vmax, v);
    }
    bool shape_ok;
    if (tr == Trajectory::U)  // starts top-left (25,80), ends top-right (75,80)
      shape_ok = std::fabs(s2.cfg.x0 - 25.0) < 1e-9 && std::fabs(s2.cfg.y0 - 80.0) < 1e-9 &&
                 std::fabs(last.x - 75.0) < 1e-6 && std::fabs(last.y - 80.0) < 1e-6;
    else  // closed loop: last point is the start point
      shape_ok = std::hypot(last.x - s2.cfg.x0, last.y - s2.cfg.y0) < 1e-6;
    // Equal arc-length steps; chords are a bit shorter only where the curve bends.
    CHECK(shape_ok && vmax - vmin < 0.05 * vmax, "%s: shape endpoints ok, speed in [%.3f, %.3f]",
          to_string(tr), vmin, vmax);
    FilterConfig a = fc, b = fc;
    a.parallel = false;
    a.lookup = Lookup::L2;
    a.scan = ScanKind::Seq;
    b.lookup = Lookup::L3;
    b.scan = ScanKind::Par;
    const RunResult ra = run_filter(s2, a), rb = run_filter(s2, b);
    CHECK(ra.rmse < 1.5 && rb.rmse < 1.5 && std::fabs(ra.rmse - rb.rmse) < 0.25,
          "%s: RMSE seq=%.4f omp=%.4f (q_pos=%.2f q_vel=%.2f, resamples %d/%d)", to_string(tr),
          ra.rmse, rb.rmse, ra.q_pos, ra.q_vel, ra.resample_count, rb.resample_count);
  }

  std::printf(g_fail ? "\n%d CHECK(S) FAILED\n" : "\nALL CHECKS PASSED\n", g_fail);
  return g_fail ? 1 : 0;
}
