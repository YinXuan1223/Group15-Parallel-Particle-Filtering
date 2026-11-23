// Stateless counter-based random numbers (Salmon et al., SC'11 idea):
// value = hash(seed, stream, step, index, draw) using the SplitMix64 mixer,
// Gaussian noise via Box-Muller. The number for particle i at step t does not
// depend on which thread computes it, so seq and OpenMP runs are reproducible.
#pragma once
#include <cmath>
#include <cstdint>

namespace pf {

enum Stream : std::uint64_t {
  kSimProcess = 1,  // ground-truth process noise
  kSimMeasure = 2,  // range measurement noise
  kInit = 3,        // initial particle cloud
  kPredict = 4,     // per-particle process noise in the filter
  kResample = 5,    // resampling uniforms
  kBench = 6        // micro-benchmarks
};

inline std::uint64_t splitmix64(std::uint64_t z) {
  z += 0x9E3779B97F4A7C15ULL;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
  return z ^ (z >> 31);
}

class CounterRNG {
 public:
  CounterRNG(std::uint64_t seed, std::uint64_t stream, std::uint64_t step)
      : base_(splitmix64(splitmix64(splitmix64(seed) ^ stream) ^ step)) {}

  std::uint64_t bits(std::uint64_t idx, std::uint64_t draw) const {
    return splitmix64(splitmix64(base_ ^ idx) + draw);
  }

  // Uniform double in [0, 1) with 53 random bits.
  double uniform(std::uint64_t idx, std::uint64_t draw) const {
    return static_cast<double>(bits(idx, draw) >> 11) * 0x1.0p-53;
  }

  // Two independent N(0,1) values from uniforms (2*pair, 2*pair+1).
  void normal2(std::uint64_t idx, std::uint64_t pair, double& z0, double& z1) const {
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    const double u1 = 1.0 - uniform(idx, 2 * pair);  // (0, 1]
    const double u2 = uniform(idx, 2 * pair + 1);
    const double r = std::sqrt(-2.0 * std::log(u1));
    const double th = kTwoPi * u2;
    z0 = r * std::cos(th);
    z1 = r * std::sin(th);
  }

 private:
  std::uint64_t base_;
};

}  // namespace pf
