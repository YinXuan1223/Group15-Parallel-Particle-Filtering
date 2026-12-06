#include "pf/simulator.hpp"

#include <algorithm>
#include <cmath>
#include <functional>
#include <stdexcept>

#include "pf/rng.hpp"

namespace pf {

namespace {

constexpr double kPi = 3.14159265358979323846264338327950288;

struct Pt {
  double x, y;
};

// Shape of the U, in absolute coordinates (area = 100 is assumed by the
// numbers below and rescaled for other areas): start top-left, straight down,
// half circle through the bottom, straight up to top-right.
Pt u_curve(double s, double area) {
  const double k = area / 100.0;
  const double xl = 25.0, xr = 75.0, ytop = 80.0, ymid = 45.0, r = 25.0;
  const double leg = ytop - ymid, arc = kPi * r, L = 2.0 * leg + arc;
  double d = s * L;  // arc length travelled
  Pt p;
  if (d <= leg) {
    p = {xl, ytop - d};
  } else if (d <= leg + arc) {
    const double phi = kPi - (d - leg) / r;  // pi (left) -> 0 (right), via bottom
    p = {50.0 + r * std::cos(phi), ymid - r * std::sin(phi)};
  } else {
    d -= leg + arc;
    p = {xr, ymid + d};
  }
  return {p.x * k, p.y * k};
}

// Classic heart curve, one loop; s = 0 is the dip at the top centre, the
// target first goes right/clockwise, reaches the bottom tip at s = 0.5.
Pt heart_raw(double s) {
  const double th = 2.0 * kPi * s, sn = std::sin(th);
  return {16.0 * sn * sn * sn,
          13.0 * std::cos(th) - 5.0 * std::cos(2 * th) - 2.0 * std::cos(3 * th) - std::cos(4 * th)};
}

// Sample the curve densely and return T+1 points equally spaced in arc length,
// so the target moves at constant speed and only its direction changes.
std::vector<Pt> constant_speed_path(const std::function<Pt(double)>& curve, int T) {
  const int K = 20000;
  std::vector<Pt> q(K + 1);
  std::vector<double> len(K + 1, 0.0);
  for (int i = 0; i <= K; ++i) q[i] = curve(static_cast<double>(i) / K);
  for (int i = 1; i <= K; ++i)
    len[i] = len[i - 1] + std::hypot(q[i].x - q[i - 1].x, q[i].y - q[i - 1].y);
  std::vector<Pt> P(static_cast<std::size_t>(T) + 1);
  int seg = 1;
  for (int t = 0; t <= T; ++t) {
    const double target = len[K] * t / T;
    while (seg < K && len[seg] < target) ++seg;
    const double span = len[seg] - len[seg - 1];
    const double a = span > 0.0 ? (target - len[seg - 1]) / span : 0.0;
    P[static_cast<std::size_t>(t)] = {q[seg - 1].x + a * (q[seg].x - q[seg - 1].x),
                                      q[seg - 1].y + a * (q[seg].y - q[seg - 1].y)};
  }
  return P;
}

}  // namespace

const char* to_string(Trajectory tr) {
  switch (tr) {
    case Trajectory::U: return "u";
    case Trajectory::Heart: return "heart";
    default: return "cv";
  }
}

Trajectory parse_trajectory(const std::string& name) {
  if (name == "cv") return Trajectory::CV;
  if (name == "u") return Trajectory::U;
  if (name == "heart") return Trajectory::Heart;
  throw std::invalid_argument("unknown trajectory '" + name + "' (cv|u|heart)");
}

Scenario make_scenario(const SimConfig& cfg) {
  if (cfg.num_landmarks < 3) throw std::invalid_argument("need >= 3 landmarks");
  if (cfg.T < 1) throw std::invalid_argument("need T >= 1");
  Scenario s;
  s.cfg = cfg;
  const int M = cfg.num_landmarks;
  const double c = 0.5 * cfg.area, R = 0.45 * cfg.area;
  for (int j = 0; j < M; ++j) {  // points on a circle: never collinear
    const double ang = 2.0 * kPi * j / M + 0.3;
    s.lx.push_back(c + R * std::cos(ang));
    s.ly.push_back(c + R * std::sin(ang));
  }

  const std::size_t T = static_cast<std::size_t>(cfg.T);
  s.truth.resize(T);
  s.z.resize(T * static_cast<std::size_t>(M));

  if (cfg.traj == Trajectory::CV) {
    s.q_pos = cfg.sigma_pos;
    s.q_vel = cfg.sigma_vel;
    State st{cfg.x0, cfg.y0, cfg.vx0, cfg.vy0};
    for (int t = 0; t < cfg.T; ++t) {
      // Same constant-velocity model as Eq. (1).
      const CounterRNG rp(cfg.seed, kSimProcess, static_cast<std::uint64_t>(t));
      double z0, z1, z2, z3;
      rp.normal2(0, 0, z0, z1);
      rp.normal2(0, 1, z2, z3);
      st.x += cfg.dt * st.vx + cfg.sigma_pos * z0;
      st.y += cfg.dt * st.vy + cfg.sigma_pos * z1;
      st.vx += cfg.sigma_vel * z2;
      st.vy += cfg.sigma_vel * z3;
      s.truth[static_cast<std::size_t>(t)] = st;
    }
  } else {
    // Deterministic shape; the seed still changes the measurement noise and
    // the filter's random numbers.
    std::vector<Pt> P;
    if (cfg.traj == Trajectory::U) {
      P = constant_speed_path([&](double u) { return u_curve(u, cfg.area); }, cfg.T);
      // Tuned over 20 seeds, N = 1e3 / 1e4: q_vel <= 0.05 loses track in the
      // half circle; (0.1, 0.2) keeps the worst-seed RMSE ~0.65.
      s.q_pos = 0.1;
      s.q_vel = 0.2;
    } else {
      // Scale the heart so its larger side is 0.6 * area, centred in the area.
      double xmn = 1e300, xmx = -1e300, ymn = 1e300, ymx = -1e300;
      for (int i = 0; i <= 2000; ++i) {
        const Pt h = heart_raw(i / 2000.0);
        xmn = std::min(xmn, h.x); xmx = std::max(xmx, h.x);
        ymn = std::min(ymn, h.y); ymx = std::max(ymx, h.y);
      }
      const double k = 0.6 * cfg.area / std::max(xmx - xmn, ymx - ymn);
      const double cx = 0.5 * (xmn + xmx), cy = 0.5 * (ymn + ymx);
      P = constant_speed_path(
          [&](double u) {
            const Pt h = heart_raw(u);
            return Pt{c + k * (h.x - cx), c + k * (h.y - cy)};
          },
          cfg.T);
      // The two cusps (top dip, bottom tip) reverse the velocity within a few
      // steps; q_vel <= 0.1 diverges, (0.5, 0.5) keeps the worst seed < 0.8.
      s.q_pos = 0.5;
      s.q_vel = 0.5;
    }
    // P[0] is the initial state x0; truth[t] = P[t+1] with v = finite difference,
    // so the first constant-velocity prediction from x0 lands exactly on P[1].
    s.cfg.x0 = P[0].x;
    s.cfg.y0 = P[0].y;
    s.cfg.vx0 = (P[1].x - P[0].x) / cfg.dt;
    s.cfg.vy0 = (P[1].y - P[0].y) / cfg.dt;
    for (std::size_t t = 0; t < T; ++t)
      s.truth[t] = {P[t + 1].x, P[t + 1].y, (P[t + 1].x - P[t].x) / cfg.dt,
                    (P[t + 1].y - P[t].y) / cfg.dt};
  }

  // Noisy ranges, Eq. (2).
  for (int t = 0; t < cfg.T; ++t) {
    const State& st = s.truth[static_cast<std::size_t>(t)];
    const CounterRNG rm(cfg.seed, kSimMeasure, static_cast<std::uint64_t>(t));
    for (int j = 0; j < M; ++j) {
      double n0, n1;
      rm.normal2(static_cast<std::uint64_t>(j), 0, n0, n1);
      const double dx = st.x - s.lx[static_cast<std::size_t>(j)];
      const double dy = st.y - s.ly[static_cast<std::size_t>(j)];
      s.z[static_cast<std::size_t>(t) * static_cast<std::size_t>(M) + static_cast<std::size_t>(j)] =
          std::sqrt(dx * dx + dy * dy) + cfg.sigma_range * n0;
    }
  }
  return s;
}

}  // namespace pf
