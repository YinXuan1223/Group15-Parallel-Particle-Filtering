#include "pf/simulator.hpp"

#include <cmath>
#include <stdexcept>

#include "pf/rng.hpp"

namespace pf {

namespace {

constexpr double kPi = 3.14159265358979323846264338327950288;

}  // namespace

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

  // Ground truth: the constant-velocity model of Eq. (1).
  State st{cfg.x0, cfg.y0, cfg.vx0, cfg.vy0};
  for (int t = 0; t < cfg.T; ++t) {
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
