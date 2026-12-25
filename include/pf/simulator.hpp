// 2D target observed through noisy ranges to fixed landmarks.
// The ground truth follows the constant-velocity model of Eq. (1) plus Gaussian
// process noise; the filter uses the same model.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace pf {

struct SimConfig {
  int T = 100;               // number of time steps
  double dt = 1.0;
  double sigma_pos = 0.05;   // process-noise std on position (Q)
  double sigma_vel = 0.02;   // process-noise std on velocity (Q)
  double sigma_range = 1.0;  // range-measurement std (sigma_j, same for all j)
  int num_landmarks = 6;
  double area = 100.0;       // landmarks placed on a circle inside [0, area]^2
  // Initial state.
  double x0 = 10.0, y0 = 10.0, vx0 = 0.6, vy0 = 0.4;
  std::uint64_t seed = 1;
};

struct State {
  double x, y, vx, vy;
};

struct Scenario {
  SimConfig cfg;               // copy of the input
  std::vector<double> lx, ly;  // landmark positions
  std::vector<State> truth;    // truth[t], t = 0..T-1 (state after t+1 steps from x0)
  std::vector<double> z;       // z[t*M + j]
  int M() const { return static_cast<int>(lx.size()); }
  const double* obs(int t) const {
    return z.data() + static_cast<std::size_t>(t) * lx.size();
  }
};

Scenario make_scenario(const SimConfig& cfg);

}  // namespace pf
