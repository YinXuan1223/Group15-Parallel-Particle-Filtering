// Presentation experiment: the same bootstrap filter as src/filter.cpp, but
// every stage has its own sequential / parallel switch, so the speedup can be
// built up one stage at a time (see presentation_exp/README.md).
//
// The stage kernels (predict, weight, normalize, scan_*, samples_*, lookup_*,
// gather) are the library's own functions; only the main loop is repeated here
// so that src/ and the main experiment (apps/pf_main.cpp) stay untouched.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "pf/common.hpp"
#include "pf/filter.hpp"
#include "pf/rng.hpp"

using namespace pf;

namespace {

const char* kStageNames[] = {"predict", "weight", "normalize", "scan", "sample", "lookup", "gather"};

struct PresentConfig {
  std::size_t N = 100000;
  Method method = Method::Multinomial;
  Lookup lookup = Lookup::L1;
  Policy policy = Policy::Always;
  std::uint64_t seed = 1;
  // Which stages run with OpenMP. A stage that is not listed runs as a plain
  // serial loop (no parallel region at all).
  bool p_predict = false, p_weight = false, p_normalize = false, p_scan = false;
  bool p_sample = false, p_lookup = false, p_gather = false;
};

struct Result {
  StageTimes st;
  double total = 0, rmse = 0, imb_lookup = 1.0;
  int resample_count = 0;
};

Result run(const Scenario& s, const PresentConfig& c) {
  const std::size_t N = c.N;
  const int T = s.cfg.T;
  Particles p, q;
  p.resize(N);
  q.resize(N);
  std::vector<double> logw(N), w(N), C(N), u(N);
  std::vector<std::int32_t> a(N);

  FilterConfig fc;  // only used by init_particles (prior, seed)
  fc.N = N;
  fc.seed = c.seed;
  SimConfig model = s.cfg;
  model.sigma_pos = s.q_pos;
  model.sigma_vel = s.q_vel;

  Result r;
  double se = 0.0, imbL = 0.0;
  const double lwN = -std::log(static_cast<double>(N)), wN = 1.0 / static_cast<double>(N);

  const double t_begin = wall_time();
  double t0 = wall_time();
  init_particles(c.p_predict, p, logw.data(), w.data(), model, fc);
  r.st.init = wall_time() - t0;

  for (int t = 0; t < T; ++t) {
    t0 = wall_time();
    predict(c.p_predict, p, model, c.seed, t);
    r.st.predict += wall_time() - t0;

    t0 = wall_time();
    weight(c.p_weight, p, s, t, logw.data());
    r.st.weight += wall_time() - t0;

    t0 = wall_time();
    const NormResult nr = normalize(c.p_normalize, N, logw.data(), w.data(), p.x.data(), p.y.data());
    r.st.normalize += wall_time() - t0;

    const State& g = s.truth[static_cast<std::size_t>(t)];
    se += (nr.ex - g.x) * (nr.ex - g.x) + (nr.ey - g.y) * (nr.ey - g.y);

    const bool do_rs = c.policy == Policy::Always || nr.ess < 0.5 * static_cast<double>(N);
    if (!do_rs) continue;
    ++r.resample_count;

    t0 = wall_time();
    if (c.p_scan)
      scan_par(w.data(), C.data(), N);
    else
      scan_seq(w.data(), C.data(), N);
    r.st.scan += wall_time() - t0;

    t0 = wall_time();
    const CounterRNG rr(c.seed, kResample, static_cast<std::uint64_t>(t));
    if (c.method == Method::Multinomial)
      samples_multinomial(c.p_sample, rr, u.data(), N);
    else
      samples_systematic(c.p_sample, rr, u.data(), N);
    r.st.sample += wall_time() - t0;

    t0 = wall_time();
    switch (c.lookup) {
      case Lookup::L1: imbL += lookup_L1(c.p_lookup, C.data(), u.data(), a.data(), N); break;
      case Lookup::L2: imbL += lookup_L2(C.data(), u.data(), a.data(), N); break;
      case Lookup::L3: imbL += lookup_L3(C.data(), u.data(), a.data(), N); break;
      case Lookup::L3d: imbL += lookup_L3d(C.data(), u.data(), a.data(), N); break;
      case Lookup::L4: imbL += lookup_L4(C.data(), u.data(), a.data(), N); break;
    }
    r.st.lookup += wall_time() - t0;

    t0 = wall_time();
    gather(c.p_gather, p, a.data(), q);
    std::swap(p, q);
    double *lw = logw.data(), *ww = w.data();
    pfor(c.p_gather, N, [=](std::size_t i) {
      lw[i] = lwN;
      ww[i] = wN;
    });
    r.st.gather += wall_time() - t0;
  }
  r.total = wall_time() - t_begin;
  r.rmse = std::sqrt(se / T);
  if (r.resample_count > 0) r.imb_lookup = imbL / r.resample_count;
  return r;
}

void usage() {
  std::cerr <<
R"(Usage: pf_present [--key value ...]
  --step     S0                 label written to the CSV (e.g. S1b)
  --desc     "..."              free-text description written to the CSV
  --par      none               comma list of stages that run with OpenMP:
                                predict,weight,normalize,scan,sample,lookup,gather  (or "all")
  --method   multinomial|systematic   (default multinomial)
  --lookup   L1|L2|L3|L3d|L4          (default L1; L2 is always serial, L3/L3d/L4 always parallel)
  --policy   always|ess               (default always: resample every step)
  --N 1e5  --T 100  --seed 1  --reps 10  --warmup 1  --threads 0 (0 = OMP_NUM_THREADS)
  --traj cv|u|heart  (default cv)
  --out file.csv     (append; stdout if empty)
)";
}

}  // namespace

int main(int argc, char** argv) {
  std::map<std::string, std::string> opt = {
      {"step", "S0"}, {"desc", ""}, {"par", "none"}, {"method", "multinomial"},
      {"lookup", "L1"}, {"policy", "always"}, {"N", "1e5"}, {"T", "100"}, {"seed", "1"},
      {"reps", "10"}, {"warmup", "1"}, {"threads", "0"}, {"traj", "cv"}, {"out", ""}};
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

  PresentConfig c;
  c.N = static_cast<std::size_t>(std::stod(opt["N"]));
  if (opt["method"] == "systematic") c.method = Method::Systematic;
  else if (opt["method"] != "multinomial") { std::cerr << "bad --method\n"; return 1; }
  const std::string lk = opt["lookup"];
  if (lk == "L1") c.lookup = Lookup::L1;
  else if (lk == "L2") c.lookup = Lookup::L2;
  else if (lk == "L3") c.lookup = Lookup::L3;
  else if (lk == "L3d") c.lookup = Lookup::L3d;
  else if (lk == "L4") c.lookup = Lookup::L4;
  else { std::cerr << "bad --lookup\n"; return 1; }
  if (c.method == Method::Multinomial && c.lookup != Lookup::L1) {
    std::cerr << "multinomial samples are unsorted: only L1 is valid\n";
    return 1;
  }
  c.policy = opt["policy"] == "ess" ? Policy::ESS : Policy::Always;

  // Parse the parallel-stage list.
  std::set<std::string> par;
  {
    std::stringstream ss(opt["par"]);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
      if (tok.empty() || tok == "none") continue;
      if (tok == "all") {
        for (const char* n : kStageNames) par.insert(n);
        continue;
      }
      bool ok = false;
      for (const char* n : kStageNames) ok = ok || tok == n;
      if (!ok) { std::cerr << "unknown stage in --par: " << tok << "\n"; return 1; }
      par.insert(tok);
    }
  }
  // L2 is serial by construction, L3/L3d/L4 parallel by construction: make the
  // recorded "lookup" flag say what actually ran.
  if (c.lookup == Lookup::L2) par.erase("lookup");
  if (c.lookup == Lookup::L3 || c.lookup == Lookup::L3d || c.lookup == Lookup::L4) par.insert("lookup");
  c.p_predict = par.count("predict");
  c.p_weight = par.count("weight");
  c.p_normalize = par.count("normalize");
  c.p_scan = par.count("scan");
  c.p_sample = par.count("sample");
  c.p_lookup = par.count("lookup");
  c.p_gather = par.count("gather");
  std::string par_str;
  for (const char* n : kStageNames)
    if (par.count(n)) par_str += (par_str.empty() ? "" : "+") + std::string(n);
  if (par_str.empty()) par_str = "none";

#ifdef _OPENMP
  const int th = std::stoi(opt["threads"]);
  if (th > 0) omp_set_num_threads(th);
#endif
  const int threads = par.empty() ? 1 : max_threads();

  SimConfig sc;
  sc.T = std::stoi(opt["T"]);
  try {
    sc.traj = parse_trajectory(opt["traj"]);
  } catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
  }
  c.seed = std::stoull(opt["seed"]);
  sc.seed = c.seed;
  const Scenario scen = make_scenario(sc);
  const int reps = std::stoi(opt["reps"]), warmup = std::stoi(opt["warmup"]);

  static const char* kHeader =
      "step,desc,method,lookup,par_stages,policy,N,T,threads,rep,total,init,predict,weight,"
      "normalize,scan_t,sample,lookup_t,gather,resample_count,rmse,imb_lookup,traj";
  std::ofstream fout;
  std::ostream* out = &std::cout;
  const std::string out_path = opt["out"];
  if (!out_path.empty()) {
    std::ifstream probe(out_path, std::ios::ate);
    const bool fresh = !probe.good() || probe.tellg() == 0;
    probe.close();
    fout.open(out_path, std::ios::app);
    if (!fout) { std::cerr << "cannot open " << out_path << "\n"; return 1; }
    out = &fout;
    if (fresh) *out << kHeader << "\n";
  } else {
    *out << kHeader << "\n";
  }
  *out << std::setprecision(9);

  std::string desc = opt["desc"];
  std::replace(desc.begin(), desc.end(), ',', ';');  // keep the CSV simple

  for (int i = 0; i < warmup; ++i) (void)run(scen, c);
  std::vector<double> totals;
  double rmse = 0.0;
  for (int rep = 0; rep < reps; ++rep) {
    const Result r = run(scen, c);
    const StageTimes& s = r.st;
    *out << opt["step"] << ',' << desc << ',' << to_string(c.method) << ',' << to_string(c.lookup)
         << ',' << par_str << ',' << to_string(c.policy) << ',' << c.N << ',' << sc.T << ','
         << threads << ',' << rep << ',' << r.total << ',' << s.init << ',' << s.predict << ','
         << s.weight << ',' << s.normalize << ',' << s.scan << ',' << s.sample << ',' << s.lookup
         << ',' << s.gather << ',' << r.resample_count << ',' << r.rmse << ',' << r.imb_lookup
         << ',' << to_string(sc.traj) << '\n';
    totals.push_back(r.total);
    rmse = r.rmse;
  }
  std::sort(totals.begin(), totals.end());
  const double med = totals.empty() ? 0.0 : totals[totals.size() / 2];
  std::fprintf(stderr, "[present] %-5s %-11s %-2s par=%-50s threads=%2d median_total=%.4fs rmse=%.3f\n",
               opt["step"].c_str(), to_string(c.method), to_string(c.lookup), par_str.c_str(),
               threads, med, rmse);
  return 0;
}
