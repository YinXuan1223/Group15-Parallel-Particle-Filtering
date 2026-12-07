#include "pf/filter.hpp"

#include <cmath>
#include <limits>
#include <utility>

#include "pf/common.hpp"
#include "pf/rng.hpp"

namespace pf {

const char* to_string(Method m) { return m == Method::Multinomial ? "multinomial" : "systematic"; }
const char* to_string(Lookup l) {
  switch (l) {
    case Lookup::L1: return "L1";
    case Lookup::L2: return "L2";
    case Lookup::L3d: return "L3d";
    case Lookup::L4: return "L4";
    default: return "L3";
  }
}
const char* to_string(ScanKind s) { return s == ScanKind::Seq ? "seq" : "par"; }
const char* to_string(Policy p) { return p == Policy::ESS ? "ess" : "always"; }

std::string sanitize(FilterConfig& fc) {
  std::string note;
  if (fc.method == Method::Multinomial && fc.lookup != Lookup::L1) {
    fc.lookup = Lookup::L1;
    note += "multinomial samples are unsorted -> lookup forced to L1. ";
  }
  if (!fc.parallel) {
    if (fc.scan == ScanKind::Par) {
      fc.scan = ScanKind::Seq;
      note += "seq mode -> scan forced to seq. ";
    }
    if (fc.lookup == Lookup::L3 || fc.lookup == Lookup::L3d || fc.lookup == Lookup::L4) {
      note += std::string("seq mode -> ") + to_string(fc.lookup) + " replaced by its serial form L2. ";
      fc.lookup = Lookup::L2;
    }
  }
  return note;
}

// ------------------------------------------------------------------ stages
void init_particles(bool par, Particles& p, double* logw, double* w,
                    const SimConfig& sc, const FilterConfig& fc) {
  const std::size_t N = p.size();
  double *x = p.x.data(), *y = p.y.data(), *vx = p.vx.data(), *vy = p.vy.data();
  const CounterRNG rng(fc.seed, kInit, 0);
  const double ps = fc.prior_pos_std, vs = fc.prior_vel_std;
  const double lw0 = -std::log(static_cast<double>(N)), w0 = 1.0 / static_cast<double>(N);
  const double x0 = sc.x0, y0 = sc.y0, vx0 = sc.vx0, vy0 = sc.vy0;
  pfor(par, N, [=](std::size_t i) {
    double z0, z1, z2, z3;
    rng.normal2(i, 0, z0, z1);
    rng.normal2(i, 1, z2, z3);
    x[i] = x0 + ps * z0;
    y[i] = y0 + ps * z1;
    vx[i] = vx0 + vs * z2;
    vy[i] = vy0 + vs * z3;
    logw[i] = lw0;
    w[i] = w0;
  });
}

// Eq. (1): constant-velocity motion + counter-based Gaussian noise.
void predict(bool par, Particles& p, const SimConfig& sc, std::uint64_t seed, int t) {
  double *x = p.x.data(), *y = p.y.data(), *vx = p.vx.data(), *vy = p.vy.data();
  const CounterRNG rng(seed, kPredict, static_cast<std::uint64_t>(t));
  const double dt = sc.dt, sp = sc.sigma_pos, sv = sc.sigma_vel;
  pfor(par, p.size(), [=](std::size_t i) {
    double z0, z1, z2, z3;
    rng.normal2(i, 0, z0, z1);
    rng.normal2(i, 1, z2, z3);
    x[i] += dt * vx[i] + sp * z0;  // uses v_{t-1}
    y[i] += dt * vy[i] + sp * z1;
    vx[i] += sv * z2;
    vy[i] += sv * z3;
  });
}

// Eq. (3) in log form: lambda_i = log w_{t-1} - sum_j (z_j - h_j(x_i))^2 / (2 sigma^2).
void weight(bool par, const Particles& p, const Scenario& s, int t, double* logw) {
  const double *x = p.x.data(), *y = p.y.data();
  const double *lx = s.lx.data(), *ly = s.ly.data(), *z = s.obs(t);
  const int M = s.M();
  const double inv2s2 = 1.0 / (2.0 * s.cfg.sigma_range * s.cfg.sigma_range);
  pfor(par, p.size(), [=](std::size_t i) {
    double acc = 0.0;
    for (int j = 0; j < M; ++j) {
      const double dx = x[i] - lx[j], dy = y[i] - ly[j];
      const double d = z[j] - std::sqrt(dx * dx + dy * dy);
      acc += d * d;
    }
    logw[i] -= acc * inv2s2;
  });
}

// Max reduction, then fused exp + sums (S, S2, Px, Py), then divide by S.
NormResult normalize(bool par, std::size_t N, double* logw, double* w,
                     const double* x, const double* y) {
  const std::ptrdiff_t n = static_cast<std::ptrdiff_t>(N);
  double lmax = -std::numeric_limits<double>::infinity();
  double S = 0.0, S2 = 0.0, Px = 0.0, Py = 0.0;
  if (par) {
#pragma omp parallel for schedule(static) reduction(max : lmax)
    for (std::ptrdiff_t i = 0; i < n; ++i) lmax = logw[i] > lmax ? logw[i] : lmax;
#pragma omp parallel for schedule(static) reduction(+ : S, S2, Px, Py)
    for (std::ptrdiff_t i = 0; i < n; ++i) {
      const double wt = std::exp(logw[i] - lmax);
      w[i] = wt;
      S += wt;
      S2 += wt * wt;
      Px += wt * x[i];
      Py += wt * y[i];
    }
  } else {
    for (std::ptrdiff_t i = 0; i < n; ++i) lmax = logw[i] > lmax ? logw[i] : lmax;
    for (std::ptrdiff_t i = 0; i < n; ++i) {
      const double wt = std::exp(logw[i] - lmax);
      w[i] = wt;
      S += wt;
      S2 += wt * wt;
      Px += wt * x[i];
      Py += wt * y[i];
    }
  }
  // Keep log-weights normalized too, so un-resampled steps carry log w_t.
  const double invS = 1.0 / S, shift = lmax + std::log(S);
  pfor(par, N, [=](std::size_t i) {
    w[i] *= invS;
    logw[i] -= shift;
  });
  return {S * S / S2, Px / S, Py / S};  // N_eff = S^2 / S2 (Eq. 4), estimate
}

// --------------------------------------------------------------- main loop
RunResult run_filter(const Scenario& s, const FilterConfig& fc) {
  const std::size_t N = fc.N;
  const bool par = fc.parallel;
  const int T = s.cfg.T;

  Particles p, q;
  p.resize(N);
  q.resize(N);
  std::vector<double> logw(N), w(N), C(N), u(N);
  std::vector<std::int32_t> a(N);

  RunResult r;
  if (fc.keep_trace) {
    r.est_x.reserve(static_cast<std::size_t>(T));
    r.est_y.reserve(static_cast<std::size_t>(T));
    r.ess.reserve(static_cast<std::size_t>(T));
    r.resampled.reserve(static_cast<std::size_t>(T));
  }
  double se = 0.0, ess_sum = 0.0, imbL = 0.0, imbG = 0.0;
  const double lwN = -std::log(static_cast<double>(N)), wN = 1.0 / static_cast<double>(N);

  // The filter's model: same dt and initial state as the scenario, but its own
  // process noise (equal to the truth's for cv, larger for u / heart).
  SimConfig model = s.cfg;
  model.sigma_pos = fc.q_pos >= 0.0 ? fc.q_pos : s.q_pos;
  model.sigma_vel = fc.q_vel >= 0.0 ? fc.q_vel : s.q_vel;
  r.q_pos = model.sigma_pos;
  r.q_vel = model.sigma_vel;

  const double t_begin = wall_time();
  double t0 = wall_time();
  init_particles(par, p, logw.data(), w.data(), model, fc);
  r.st.init = wall_time() - t0;

  for (int t = 0; t < T; ++t) {
    t0 = wall_time();
    predict(par, p, model, fc.seed, t);
    r.st.predict += wall_time() - t0;

    t0 = wall_time();
    weight(par, p, s, t, logw.data());
    r.st.weight += wall_time() - t0;

    t0 = wall_time();
    const NormResult nr = normalize(par, N, logw.data(), w.data(), p.x.data(), p.y.data());
    r.st.normalize += wall_time() - t0;

    // Estimate is taken BEFORE resampling.
    const State& g = s.truth[static_cast<std::size_t>(t)];
    se += (nr.ex - g.x) * (nr.ex - g.x) + (nr.ey - g.y) * (nr.ey - g.y);
    ess_sum += nr.ess;

    const bool do_rs = fc.policy == Policy::Always || nr.ess < fc.ess_ratio * static_cast<double>(N);
    if (fc.keep_trace) {
      r.est_x.push_back(nr.ex);
      r.est_y.push_back(nr.ey);
      r.ess.push_back(nr.ess);
      r.resampled.push_back(do_rs ? 1 : 0);
    }
    if (!do_rs) continue;
    ++r.resample_count;

    t0 = wall_time();
    if (fc.scan == ScanKind::Par)
      scan_par(w.data(), C.data(), N);
    else
      scan_seq(w.data(), C.data(), N);
    r.st.scan += wall_time() - t0;

    t0 = wall_time();
    const CounterRNG rr(fc.seed, kResample, static_cast<std::uint64_t>(t));
    if (fc.method == Method::Multinomial)
      samples_multinomial(par, rr, u.data(), N);
    else
      samples_systematic(par, rr, u.data(), N);
    r.st.sample += wall_time() - t0;

    t0 = wall_time();
    switch (fc.lookup) {
      case Lookup::L1: imbL += lookup_L1(par, C.data(), u.data(), a.data(), N); break;
      case Lookup::L2: imbL += lookup_L2(C.data(), u.data(), a.data(), N); break;
      case Lookup::L3: imbL += lookup_L3(C.data(), u.data(), a.data(), N); break;
      case Lookup::L3d: imbL += lookup_L3d(C.data(), u.data(), a.data(), N); break;
      case Lookup::L4: imbL += lookup_L4(C.data(), u.data(), a.data(), N); break;
    }
    r.st.lookup += wall_time() - t0;

    t0 = wall_time();
    imbG += gather(par, p, a.data(), q);
    std::swap(p, q);  // O(1) buffer swap
    double *lw = logw.data(), *ww = w.data();
    pfor(par, N, [=](std::size_t i) {
      lw[i] = lwN;
      ww[i] = wN;
    });
    r.st.gather += wall_time() - t0;
  }
  r.total = wall_time() - t_begin;

  r.rmse = std::sqrt(se / T);
  r.mean_ess = ess_sum / T;
  if (r.resample_count > 0) {
    r.imb_lookup = imbL / r.resample_count;
    r.imb_gather = imbG / r.resample_count;
  }
  return r;
}

}  // namespace pf
