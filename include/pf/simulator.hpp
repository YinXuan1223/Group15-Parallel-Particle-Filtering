// 2D target observed through noisy ranges to fixed landmarks.
// Three ground-truth trajectories:
//   cv    : constant velocity + Gaussian process noise (the model of Eq. 1)
//   u     : deterministic U shape (down, half circle, up), constant speed
//   heart : deterministic heart curve (one closed loop), constant speed
// The filter always uses the constant-velocity model of Eq. (1); for u / heart
// the turns are absorbed by a larger process noise (Scenario::q_pos / q_vel).
#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace pf {

enum class Trajectory { CV, U, Heart };
const char* to_string(Trajectory tr);
// "cv" | "u" | "heart"; throws std::invalid_argument otherwise.
Trajectory parse_trajectory(const std::string& name);

struct SimConfig {
  int T = 100;               // number of time steps
  double dt = 1.0;
  double sigma_pos = 0.05;   // cv truth: process-noise std on position (Q)
  double sigma_vel = 0.02;   // cv truth: process-noise std on velocity (Q)
  double sigma_range = 1.0;  // range-measurement std (sigma_j, same for all j)
  int num_landmarks = 6;
  double area = 100.0;       // landmarks placed on a circle inside [0, area]^2
  // Initial state. Used as given for cv; for u / heart make_scenario overwrites
  // it (in Scenario::cfg) with the curve's start point and first velocity.
  double x0 = 10.0, y0 = 10.0, vx0 = 0.6, vy0 = 0.4;
  Trajectory traj = Trajectory::CV;
  std::uint64_t seed = 1;
};

struct State {
  double x, y, vx, vy;
};

struct Scenario {
  SimConfig cfg;               // copy of the input, with the actual initial state
  std::vector<double> lx, ly;  // landmark positions
  std::vector<State> truth;    // truth[t], t = 0..T-1 (state after t+1 steps from x0)
  std::vector<double> z;       // z[t*M + j]
  // Recommended process-noise std for the filter's prediction step.
  // cv: equal to the truth's sigma_pos / sigma_vel (no model mismatch).
  // u / heart: larger, so a constant-velocity model can follow the turns.
  double q_pos = 0.0, q_vel = 0.0;
  int M() const { return static_cast<int>(lx.size()); }
  const double* obs(int t) const {
    return z.data() + static_cast<std::size_t>(t) * lx.size();
  }
};

Scenario make_scenario(const SimConfig& cfg);

}  // namespace pf
