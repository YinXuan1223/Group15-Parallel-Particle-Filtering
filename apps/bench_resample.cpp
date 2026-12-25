// Resampling micro-benchmark on FIXED weight arrays (uniform / peaked / skewed)
// with PRECOMPUTED samples, so random generation is timed separately from the
// scan, lookup and gather kernels.
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#include "pf/common.hpp"
#include "pf/resample.hpp"

using namespace pf;

static std::vector<double> make_weights(const std::string& dist, std::size_t N) {
  std::vector<double> w(N);
  const double n = static_cast<double>(N);
  if (dist == "uniform") {
    std::fill(w.begin(), w.end(), 1.0);
  } else if (dist == "peaked") {
    // 90% of the mass in a narrow bump at N/2, 10% spread uniformly.
    const double c = 0.5 * n, sd = std::max(1.0, 0.005 * n);
    double G = 0.0;
    for (std::size_t i = 0; i < N; ++i) {
      const double d = (static_cast<double>(i) - c) / sd;
      w[i] = std::exp(-0.5 * d * d);
      G += w[i];
    }
    for (std::size_t i = 0; i < N; ++i) w[i] = 0.1 / n + 0.9 * w[i] / G;
  } else if (dist == "skewed") {
    // Exponentially decaying mass: front-heavy with a long light tail.
    for (std::size_t i = 0; i < N; ++i) w[i] = std::exp(-10.0 * static_cast<double>(i) / n);
  } else if (dist == "gap") {
    // Worst case for L3: 37% of the mass on the first 1% of particles, 63% on the
    // last 1%, a 98% run of near-zero weights (0.1% of the mass) in between. The
    // sample u = 0.37 where the gap sits is never a block boundary for p <= 12,
    // so one thread (and, for L3d, one chunk) walks ~0.98 N steps alone.
    const std::size_t m = std::max<std::size_t>(1, N / 100);
    std::fill(w.begin(), w.end(), 0.001 / n);
    for (std::size_t i = 0; i < m && i < N; ++i) w[i] = 0.37 / static_cast<double>(m);
    for (std::size_t i = N - std::min(m, N); i < N; ++i) w[i] = 0.629 / static_cast<double>(m);
  } else {
    throw std::invalid_argument("unknown dist " + dist);
  }
  double S = 0.0;
  for (double v : w) S += v;
  for (double& v : w) v /= S;
  return w;
}

struct Stat {
  double med, mn, mx, imb;
};

static Stat measure(int warmup, int reps, const std::function<double()>& f) {
  for (int i = 0; i < warmup; ++i) (void)f();
  std::vector<double> ts, imb;
  for (int i = 0; i < reps; ++i) {
    const double t0 = wall_time();
    imb.push_back(f());
    ts.push_back(wall_time() - t0);
  }
  auto med = [](std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const std::size_t m = v.size() / 2;
    return v.size() % 2 ? v[m] : 0.5 * (v[m - 1] + v[m]);
  };
  return {med(ts), *std::min_element(ts.begin(), ts.end()),
          *std::max_element(ts.begin(), ts.end()), med(imb)};
}

int main(int argc, char** argv) {
  std::map<std::string, std::string> opt = {{"N", "1000000"}, {"dist", "all"}, {"reps", "11"},
                                            {"warmup", "2"}, {"threads", "0"}, {"seed", "1"},
                                            {"out", ""}, {"set", "all"}, {"chunks", "16"}};
  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    if (k.rfind("--", 0) != 0 || i + 1 >= argc || !opt.count(k.substr(2))) {
      std::cerr << "usage: bench_resample --N 1e6 --dist all|<list of uniform,peaked,skewed,gap> "
                   "--reps 11 --warmup 2 --threads 0 --out results/resample.csv\n"
                   "       --set all|balance   (balance: only the L2/L3/L3d/L4 lookups)\n"
                   "       --chunks 16         (comma list of L3d chunks per thread)\n";
      return 1;
    }
    opt[k.substr(2)] = argv[++i];
  }
#ifdef _OPENMP
  if (std::stoi(opt["threads"]) > 0) omp_set_num_threads(std::stoi(opt["threads"]));
#endif
  const std::size_t N = static_cast<std::size_t>(std::stod(opt["N"]));
  const int reps = std::stoi(opt["reps"]), warmup = std::stoi(opt["warmup"]);
  const int P = max_threads();
  auto split = [](const std::string& s) {
    std::vector<std::string> v;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ','))
      if (!tok.empty()) v.push_back(tok);
    return v;
  };
  // "all" keeps its original meaning (the three distributions of the main experiment).
  std::vector<std::string> dists = {"uniform", "peaked", "skewed"};
  if (opt["dist"] != "all") dists = split(opt["dist"]);
  std::vector<int> chunks;
  for (const std::string& c : split(opt["chunks"])) chunks.push_back(std::stoi(c));
  const bool balance_only = opt["set"] == "balance";
  if (!balance_only && opt["set"] != "all") { std::cerr << "--set must be all|balance\n"; return 1; }

  std::ofstream fout;
  std::ostream* out = &std::cout;
  bool header = true;
  if (!opt["out"].empty()) {
    std::ifstream chk(opt["out"], std::ios::ate);
    header = !chk.good() || chk.tellg() == 0;
    fout.open(opt["out"], std::ios::app);
    out = &fout;
  }
  if (header) *out << "dist,N,threads,op,variant,median_s,min_s,max_s,imbalance\n";
  *out << std::setprecision(9);

  const CounterRNG rng(std::stoull(opt["seed"]), kBench, 0);
  for (const std::string& dist : dists) {
    const std::vector<double> w = make_weights(dist, N);
    std::vector<double> C(N), Cs(N), um(N), us(N), utmp(N);
    std::vector<std::int32_t> a(N), ref(N);
    scan_seq(w.data(), C.data(), N);  // fixed CDF for the lookup kernels
    samples_multinomial(false, rng, um.data(), N);
    samples_systematic(false, rng, us.data(), N);
    Particles in, outp;
    in.resize(N);
    outp.resize(N);
    for (std::size_t i = 0; i < N; ++i) in.x[i] = in.y[i] = in.vx[i] = in.vy[i] = double(i);

    struct Op { std::string op, variant; std::function<double()> f; };
    const double *pw = w.data(), *pC = C.data(), *pum = um.data(), *pus = us.data();
    double *pCs = Cs.data(), *pu = utmp.data();
    std::int32_t* pa = a.data();
    std::vector<Op> ops = {
        {"scan", "seq", [&] { scan_seq(pw, pCs, N); return 1.0; }},
        {"scan", "par", [&] { scan_par(pw, pCs, N); return 1.0; }},
        {"sample", "multinomial-seq", [&] { samples_multinomial(false, rng, pu, N); return 1.0; }},
        {"sample", "multinomial-par", [&] { samples_multinomial(true, rng, pu, N); return 1.0; }},
        {"sample", "systematic-seq", [&] { samples_systematic(false, rng, pu, N); return 1.0; }},
        {"sample", "systematic-par", [&] { samples_systematic(true, rng, pu, N); return 1.0; }},
        {"lookup", "L1-seq-multinomial", [&] { return lookup_L1(false, pC, pum, pa, N); }},
        {"lookup", "L1-par-multinomial", [&] { return lookup_L1(true, pC, pum, pa, N); }},
        {"lookup", "L1-seq-systematic", [&] { return lookup_L1(false, pC, pus, pa, N); }},
        {"lookup", "L1-par-systematic", [&] { return lookup_L1(true, pC, pus, pa, N); }},
        {"lookup", "L2-systematic", [&] { return lookup_L2(pC, pus, pa, N); }},
        {"lookup", "L3-systematic", [&] { return lookup_L3(pC, pus, pa, N); }},
        {"gather", "seq", [&] { return gather(false, in, pa, outp); }},
        {"gather", "par", [&] { return gather(true, in, pa, outp); }},
    };
    // Load-balanced forms of L3: L3d<c> (c chunks per thread, dynamic) and L4 (Merge Path).
    std::vector<Op> bal;
    for (int c : chunks)
      bal.push_back({"lookup", "L3d" + std::to_string(c) + "-systematic",
                     [&, c] { return lookup_L3d(pC, pus, pa, N, c); }});
    bal.push_back({"lookup", "L4-systematic", [&] { return lookup_L4(pC, pus, pa, N); }});
    if (balance_only) {  // only the lookups compared in the load-balance experiment
      std::vector<Op> keep;
      for (const Op& o : ops)
        if (o.variant == "L2-systematic" || o.variant == "L3-systematic") keep.push_back(o);
      ops = keep;
      ops.insert(ops.end(), bal.begin(), bal.end());
    } else {  // full set: insert them after L3, before gather
      auto it = std::find_if(ops.begin(), ops.end(), [](const Op& o) { return o.op == "gather"; });
      ops.insert(it, bal.begin(), bal.end());
    }
    for (const Op& o : ops) {
      // gather uses the ancestors from L2 so its access pattern is realistic
      if (o.op == "gather") lookup_L2(pC, pus, pa, N);
      const Stat s = measure(warmup, reps, o.f);
      *out << dist << ',' << N << ',' << P << ',' << o.op << ',' << o.variant << ',' << s.med
           << ',' << s.mn << ',' << s.mx << ',' << s.imb << '\n';
    }

    // Sanity: every lookup must agree with L2 on identical (C, u).
    lookup_L2(pC, pus, ref.data(), N);
    auto same = [&] { return std::memcmp(ref.data(), pa, N * sizeof(std::int32_t)) == 0; };
    lookup_L3(pC, pus, pa, N);
    const bool ok3 = same();
    lookup_L1(true, pC, pus, pa, N);
    const bool ok1 = same();
    bool ok3d = true;
    for (int c : chunks) {
      lookup_L3d(pC, pus, pa, N, c);
      ok3d = ok3d && same();
    }
    lookup_L4(pC, pus, pa, N);
    const bool ok4 = same();
    std::cerr << "[bench] dist=" << dist << " N=" << N << " threads=" << P
              << " L1==L2:" << (ok1 ? "yes" : "NO") << " L3==L2:" << (ok3 ? "yes" : "NO")
              << " L3d==L2:" << (ok3d ? "yes" : "NO") << " L4==L2:" << (ok4 ? "yes" : "NO") << "\n";
  }
  return 0;
}
