// End-to-end particle-filter experiment. Appends one CSV row per (seed, rep).
#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "pf/common.hpp"
#include "pf/filter.hpp"

using namespace pf;

static void usage() {
  std::cerr <<
R"(Usage: pf_main [--key value ...]
  --mode     seq|omp                  (default omp)
  --method   multinomial|systematic   (default systematic)
  --lookup   auto|L1|L2|L3|L3d|L4     (auto: multinomial->L1, seq+systematic->L2, omp+systematic->L3;
                                       L3d = L3 with dynamic chunks, L4 = Merge Path)
  --scan     auto|seq|par             (auto: seq mode->seq, omp mode->par)
  --policy   ess|always               (resample when N_eff < ratio*N, or every step)
  --ess-ratio 0.5
  --N 10000   --T 100   --seed 1   --seeds 1   --reps 1   --warmup 0
  --threads 0 (0 = use OMP_NUM_THREADS)
  --traj     cv|u|heart              (ground truth: constant velocity, U shape, heart)
  --q-pos -1  --q-vel -1   (filter process-noise std; <0 = per-trajectory default)
  --landmarks 6   --sigma-range 1.0
  --out results/e2e.csv    (append CSV; prints to stdout if empty)
  --trace file.csv         (per-step estimates for the first seed)
)";
}

static const char* kHeader =
    "mode,method,lookup,scan,policy,N,T,threads,seed,rep,total,init,predict,weight,"
    "normalize,scan_t,sample,lookup_t,gather,resample_count,rmse,mean_ess,imb_lookup,imb_gather,"
    "traj,q_pos,q_vel";

static bool file_is_empty(const std::string& path) {
  std::ifstream f(path, std::ios::ate);
  return !f.good() || f.tellg() == 0;
}

int main(int argc, char** argv) {
  std::map<std::string, std::string> opt = {
      {"mode", "omp"}, {"method", "systematic"}, {"lookup", "auto"}, {"scan", "auto"},
      {"policy", "ess"}, {"ess-ratio", "0.5"}, {"N", "10000"}, {"T", "100"},
      {"seed", "1"}, {"seeds", "1"}, {"reps", "1"}, {"warmup", "0"}, {"threads", "0"},
      {"landmarks", "6"}, {"sigma-range", "1.0"}, {"out", ""}, {"trace", ""},
      {"traj", "cv"}, {"q-pos", "-1"}, {"q-vel", "-1"}};
  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    if (k == "-h" || k == "--help") { usage(); return 0; }
    if (k.rfind("--", 0) != 0 || i + 1 >= argc || !opt.count(k.substr(2))) {
      std::cerr << "bad argument: " << k << "\n";
      usage();
      return 1;
    }
    opt[k.substr(2)] = argv[++i];
  }

  FilterConfig fc;
  fc.parallel = opt["mode"] == "omp";
  if (!fc.parallel && opt["mode"] != "seq") { std::cerr << "--mode must be seq|omp\n"; return 1; }
  fc.method = opt["method"] == "multinomial" ? Method::Multinomial : Method::Systematic;
  fc.policy = opt["policy"] == "always" ? Policy::Always : Policy::ESS;
  fc.ess_ratio = std::stod(opt["ess-ratio"]);
  fc.N = static_cast<std::size_t>(std::stod(opt["N"]));  // accepts 1e6
  fc.q_pos = std::stod(opt["q-pos"]);
  fc.q_vel = std::stod(opt["q-vel"]);

  const std::string lk = opt["lookup"];
  if (lk == "L1") fc.lookup = Lookup::L1;
  else if (lk == "L2") fc.lookup = Lookup::L2;
  else if (lk == "L3") fc.lookup = Lookup::L3;
  else if (lk == "L3d") fc.lookup = Lookup::L3d;
  else if (lk == "L4") fc.lookup = Lookup::L4;
  else if (lk != "auto") { std::cerr << "--lookup must be auto|L1|L2|L3|L3d|L4\n"; return 1; }
  else if (fc.method == Method::Multinomial) fc.lookup = Lookup::L1;
  else fc.lookup = fc.parallel ? Lookup::L3 : Lookup::L2;

  const std::string sk = opt["scan"];
  if (sk == "seq") fc.scan = ScanKind::Seq;
  else if (sk == "par") fc.scan = ScanKind::Par;
  else fc.scan = fc.parallel ? ScanKind::Par : ScanKind::Seq;

  const std::string note = sanitize(fc);
  if (!note.empty()) std::cerr << "[pf] note: " << note << "\n";

#ifdef _OPENMP
  const int th = std::stoi(opt["threads"]);
  if (th > 0) omp_set_num_threads(th);
#endif
  const int threads = fc.parallel ? max_threads() : 1;

  SimConfig sc;
  sc.T = std::stoi(opt["T"]);
  sc.num_landmarks = std::stoi(opt["landmarks"]);
  sc.sigma_range = std::stod(opt["sigma-range"]);
  try {
    sc.traj = parse_trajectory(opt["traj"]);
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
  const std::uint64_t seed0 = std::stoull(opt["seed"]);
  const int seeds = std::stoi(opt["seeds"]), reps = std::stoi(opt["reps"]),
            warmup = std::stoi(opt["warmup"]);

  std::ofstream fout;
  std::ostream* out = &std::cout;
  const std::string out_path = opt["out"];
  if (!out_path.empty()) {
    const bool fresh = file_is_empty(out_path);
    fout.open(out_path, std::ios::app);
    if (!fout) { std::cerr << "cannot open " << out_path << "\n"; return 1; }
    out = &fout;
    if (fresh) *out << kHeader << "\n";
  } else {
    *out << kHeader << "\n";
  }
  *out << std::setprecision(9);

  std::vector<double> totals, rmses;
  int last_rs = 0;
  for (int sd = 0; sd < seeds; ++sd) {
    sc.seed = seed0 + static_cast<std::uint64_t>(sd);
    fc.seed = sc.seed;
    const Scenario scen = make_scenario(sc);  // same observations for seq & omp
    for (int w = 0; w < warmup; ++w) (void)run_filter(scen, fc);
    for (int rep = 0; rep < reps; ++rep) {
      fc.keep_trace = (sd == 0 && rep == 0 && !opt["trace"].empty());
      const RunResult r = run_filter(scen, fc);
      const StageTimes& s = r.st;
      *out << (fc.parallel ? "omp" : "seq") << ',' << to_string(fc.method) << ','
           << to_string(fc.lookup) << ',' << to_string(fc.scan) << ',' << to_string(fc.policy)
           << ',' << fc.N << ',' << sc.T << ',' << threads << ',' << sc.seed << ',' << rep << ','
           << r.total << ',' << s.init << ',' << s.predict << ',' << s.weight << ','
           << s.normalize << ',' << s.scan << ',' << s.sample << ',' << s.lookup << ','
           << s.gather << ',' << r.resample_count << ',' << r.rmse << ',' << r.mean_ess << ','
           << r.imb_lookup << ',' << r.imb_gather << ',' << to_string(sc.traj) << ','
           << r.q_pos << ',' << r.q_vel << '\n';
      totals.push_back(r.total);
      rmses.push_back(r.rmse);
      last_rs = r.resample_count;

      if (fc.keep_trace) {
        std::ofstream tf(opt["trace"]);
        tf << std::setprecision(9);
        // Comment line (pandas: comment="#"): shape, start point x0, landmarks.
        tf << "# traj=" << to_string(sc.traj) << " start=" << scen.cfg.x0 << ','
           << scen.cfg.y0 << " landmarks=";
        for (int j = 0; j < scen.M(); ++j)
          tf << (j ? ";" : "") << scen.lx[static_cast<std::size_t>(j)] << ','
             << scen.ly[static_cast<std::size_t>(j)];
        tf << "\n";
        tf << "t,true_x,true_y,est_x,est_y,ess,resampled\n";
        for (int t = 0; t < sc.T; ++t) {
          const std::size_t ti = static_cast<std::size_t>(t);
          tf << t << ',' << scen.truth[ti].x << ',' << scen.truth[ti].y << ',' << r.est_x[ti]
             << ',' << r.est_y[ti] << ',' << r.ess[ti] << ',' << int(r.resampled[ti]) << '\n';
        }
      }
    }
  }

  auto median = [](std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const std::size_t m = v.size() / 2;
    return v.size() % 2 ? v[m] : 0.5 * (v[m - 1] + v[m]);
  };
  std::fprintf(stderr,
               "[pf] traj=%s mode=%s method=%s lookup=%s scan=%s policy=%s N=%zu T=%d threads=%d "
               "median_total=%.4fs median_rmse=%.3f resamples(last)=%d\n",
               to_string(sc.traj), fc.parallel ? "omp" : "seq", to_string(fc.method),
               to_string(fc.lookup),
               to_string(fc.scan), to_string(fc.policy), fc.N, sc.T, threads, median(totals),
               median(rmses), last_rs);
  return 0;
}
