#!/usr/bin/env python3
"""Make all figures from results/*.csv  ->  results/figs/*.png

  python3 scripts/plot.py            # uses results/
  python3 scripts/plot.py --dir xyz
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

STAGES = ["init", "predict", "weight", "normalize", "scan_t", "sample", "lookup_t", "gather"]
STAGE_LABEL = {"scan_t": "scan", "lookup_t": "lookup"}
PAR_STAGES = STAGES[1:]  # init runs once, so it is left out of the per-stage speedup
# Bytes moved per particle per resampling step inside the "gather" timer:
# read a[k] (4) + read x,y,vx,vy (32) + write x,y,vx,vy (32) + reset logw,w (16).
GATHER_BYTES = 84
SPREAD_WARN = 0.05  # flag configurations whose IQR / median exceeds 5 %


def load(path):
    if not os.path.exists(path):
        print(f"[plot] skip (missing): {path}")
        return None
    return pd.read_csv(path)


def save(fig, outdir, name):
    path = os.path.join(outdir, name)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[plot] wrote {path}")


def fmtN(n):
    return f"N=1e{len(str(int(n))) - 1}" if str(int(n)).strip("0") == "1" else f"N={int(n)}"


def thread_axis(ax, ts):
    """Log2 thread axis labelled with the thread counts actually measured (e.g. 3, 6, 10)."""
    ax.set_xscale("log", base=2)
    ax.set_xticks(ts)
    ax.set_xticklabels([str(int(t)) for t in ts])
    ax.minorticks_off()


# --------------------------------------------------------------- end-to-end
def e2e(df, outdir, tag=""):
    keys = ["mode", "method", "lookup", "scan", "policy", "N", "threads"]
    cols = ["total"] + STAGES + ["imb_lookup", "imb_gather", "resample_count", "rmse", "T"]
    grp = df.groupby(keys)
    med = grp[cols].median()
    # Spread of the end-to-end time across repetitions (and seeds): quartiles + count.
    med["total_q25"] = grp.total.quantile(0.25)
    med["total_q75"] = grp.total.quantile(0.75)
    med["n_runs"] = grp.total.size()
    med = med.reset_index()
    rows, stage_rows = [], []
    ts_all = sorted(med[med["mode"] == "omp"].threads.unique())

    spread = med[keys + ["n_runs", "total", "total_q25", "total_q75"]].copy()
    spread["iqr_rel"] = (spread.total_q75 - spread.total_q25) / spread.total
    spread.round(6).to_csv(os.path.join(outdir, f"spread{tag}.csv"), index=False)
    noisy = spread[spread.iqr_rel > SPREAD_WARN]
    print(f"[plot] spread{tag}.csv: median IQR/median = {spread.iqr_rel.median():.3f}, "
          f"{len(noisy)}/{len(spread)} configurations above {SPREAD_WARN:.0%}")

    for policy in sorted(med.policy.unique()):
        m = med[med.policy == policy]
        seq = m[m["mode"] == "seq"]
        omp = m[m["mode"] == "omp"]

        def baseline(method, N):
            b = seq[(seq.method == method) & (seq.N == N)]
            if method == "systematic":
                b = b[b.lookup == "L2"]  # O(N) merge walk is the fair reference
            return None if b.empty else b.total.iloc[0]

        # (Q1) speedup and efficiency
        fig, ax = plt.subplots(2, 2, figsize=(11, 8))
        for col, (method, lk) in enumerate([("multinomial", "L1"), ("systematic", "L3")]):
            par = omp[(omp.method == method) & (omp.lookup == lk) & (omp.scan == "par")]
            for N, g in par.groupby("N"):
                tseq = baseline(method, N)
                if tseq is None:
                    continue
                g = g.sort_values("threads")
                sp = tseq / g.total
                # Error bars: speedup at the parallel run's quartiles (baseline at its median).
                sp_lo, sp_hi = tseq / g.total_q75, tseq / g.total_q25
                yerr = [sp - sp_lo, sp_hi - sp]
                ax[0, col].errorbar(g.threads, sp, yerr=yerr, fmt="o-", capsize=3, label=fmtN(N))
                ax[1, col].errorbar(g.threads, sp / g.threads,
                                    yerr=[e / g.threads for e in yerr], fmt="o-", capsize=3,
                                    label=fmtN(N))
                for p, s, lo, hi in zip(g.threads, sp, sp_lo, sp_hi):
                    rows.append(dict(policy=policy, method=method, lookup=lk, N=N, threads=p,
                                     speedup=round(s, 3), speedup_q25=round(lo, 3),
                                     speedup_q75=round(hi, 3), efficiency=round(s / p, 3)))
            if not par.empty:
                ts = sorted(par.threads.unique())
                ax[0, col].plot(ts, ts, "k--", lw=0.8, label="ideal")
            ax[0, col].set_title(f"{method} ({lk}, parallel scan) — speedup")
            ax[1, col].set_title(f"{method} — parallel efficiency")
            for r in range(2):
                ax[r, col].set_xlabel("threads")
                thread_axis(ax[r, col], ts_all)
                ax[r, col].grid(alpha=0.3)
                ax[r, col].legend(fontsize=8)
        ax[0, 0].set_ylabel("S(p) = T_seq / T_p")
        ax[1, 0].set_ylabel("E(p) = S(p) / p")
        fig.suptitle(f"End-to-end speedup (policy={policy}; bars = IQR over runs)")
        save(fig, outdir, f"speedup_{policy}{tag}.png")

        # (Q2) per-stage speedup T_stage(seq, L2) / T_stage(omp, L3, parallel scan),
        # plus the bandwidth the gather stage achieves.
        sseq = seq[(seq.method == "systematic") & (seq.lookup == "L2")]
        somp = omp[(omp.method == "systematic") & (omp.lookup == "L3") & (omp.scan == "par")]
        if not sseq.empty and not somp.empty:
            fig, axs = plt.subplots(2, 4, figsize=(17, 8))
            axs = axs.ravel()
            ts = sorted(somp.threads.unique())
            for N, gN in somp.groupby("N"):
                b = sseq[sseq.N == N]
                if b.empty:
                    continue
                b = b.iloc[0]
                gN = gN.sort_values("threads")
                for si, st in enumerate(PAR_STAGES):
                    ok = (gN[st] > 0) & (b[st] > 0)
                    if not ok.any():
                        continue
                    s = b[st] / gN[st][ok]
                    axs[si].plot(gN.threads[ok], s, "o-", ms=3, label=fmtN(N))
                    for p, tp, sv in zip(gN.threads[ok], gN[st][ok], s):
                        stage_rows.append(dict(policy=policy, N=N, threads=p,
                                               stage=STAGE_LABEL.get(st, st), t_seq=b[st],
                                               t_omp=tp, speedup=round(sv, 3)))
                ok = gN.gather > 0
                if ok.any():
                    bw = GATHER_BYTES * N * gN.resample_count[ok] / gN.gather[ok] / 1e9
                    axs[7].plot(gN.threads[ok], bw, "o-", ms=3, label=fmtN(N))
                    for p, v in zip(gN.threads[ok], bw):
                        stage_rows.append(dict(policy=policy, N=N, threads=p,
                                               stage="gather_GBps", speedup=round(v, 3)))
            for si, st in enumerate(PAR_STAGES):
                axs[si].plot(ts, ts, "k--", lw=0.8, label="ideal")
                axs[si].axhline(1.0, color="gray", lw=0.6)
                axs[si].set_title(STAGE_LABEL.get(st, st))
                axs[si].set_ylabel("T_seq / T_p")
            axs[7].set_title(f"gather achieved bandwidth ({GATHER_BYTES} B/particle)")
            axs[7].set_ylabel("GB/s")
            for a in axs:
                a.set_xlabel("threads")
                thread_axis(a, ts_all)
                a.grid(alpha=0.3)
            axs[0].legend(fontsize=7)
            axs[7].legend(fontsize=7)
            fig.suptitle(f"Per-stage speedup, systematic: seq L2 vs omp L3 + parallel scan "
                         f"(policy={policy})")
            save(fig, outdir, f"stage_speedup_{policy}{tag}.png")

        # (Q2) stage breakdown: seq vs omp@max threads, systematic
        pmax = omp.threads.max() if not omp.empty else None
        bars = []
        abs_pairs = []  # (N, [(label, row), ...]) for the absolute-time figure
        for N in sorted(m.N.unique()):
            s = seq[(seq.method == "systematic") & (seq.lookup == "L2") & (seq.N == N)]
            o = omp[(omp.method == "systematic") & (omp.lookup == "L3") & (omp.scan == "par")
                    & (omp.N == N) & (omp.threads == pmax)]
            pair = []
            for lab, d in (("seq", s), (f"omp p={pmax}", o)):
                if not d.empty:
                    r = d.iloc[0]
                    bars.append((f"{fmtN(N)}\n{lab}", [r[c] / r["total"] for c in STAGES]))
                    pair.append((lab, r))
            if pair:
                abs_pairs.append((N, pair))
        if abs_pairs:
            # Same data in absolute time (ms per filter step). N spans orders of
            # magnitude, so each N gets its own panel and y-axis.
            colors = plt.rcParams["axes.prop_cycle"].by_key()["color"]
            fig, axs = plt.subplots(1, len(abs_pairs), figsize=(2.3 * len(abs_pairs) + 1.5, 4.5),
                                    squeeze=False)
            for ax, (N, pair) in zip(axs[0], abs_pairs):
                tops = []
                for xi, (lab, r) in enumerate(pair):
                    bottom = 0.0
                    for si, st in enumerate(STAGES):
                        v = r[st] / r["T"] * 1e3
                        ax.bar(xi, v, bottom=bottom, color=colors[si % len(colors)],
                               label=STAGE_LABEL.get(st, st) if xi == 0 else None)
                        bottom += v
                    tot = r["total"] / r["T"] * 1e3
                    tops.append(tot)
                    txt = f"{tot:.3g} ms"
                    if xi > 0:
                        txt += f"\n{pair[0][1]['total'] / r['total']:.1f}×"
                    ax.text(xi, tot, txt, ha="center", va="bottom", fontsize=8)
                ax.set_xticks(range(len(pair)))
                ax.set_xticklabels([p[0] for p in pair], fontsize=8)
                ax.set_ylim(0, max(tops) * 1.2)
                ax.set_title(fmtN(N), fontsize=10)
            axs[0][0].set_ylabel("time per filter step [ms]")
            axs[0][-1].legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
            fig.suptitle(f"Per-stage time, systematic: seq L2 vs omp L3 (policy={policy})")
            save(fig, outdir, f"stage_time_{policy}{tag}.png")
        if bars:
            fig, ax = plt.subplots(figsize=(max(6, 1.1 * len(bars)), 5))
            bottom = [0.0] * len(bars)
            for si, st in enumerate(STAGES):
                vals = [b[1][si] for b in bars]
                ax.bar(range(len(bars)), vals, bottom=bottom, label=STAGE_LABEL.get(st, st))
                bottom = [x + y for x, y in zip(bottom, vals)]
            ax.set_xticks(range(len(bars)))
            ax.set_xticklabels([b[0] for b in bars], fontsize=8)
            ax.set_ylabel("fraction of end-to-end time")
            ax.set_title(f"Per-stage breakdown, systematic (policy={policy})")
            ax.legend(bbox_to_anchor=(1.01, 1), loc="upper left", fontsize=8)
            save(fig, outdir, f"stage_breakdown_{policy}{tag}.png")

        # (Q3) lookup variants end-to-end, largest N
        Nmax = m.N.max()
        sysd = omp[(omp.method == "systematic") & (omp.scan == "par") & (omp.N == Nmax)]
        if not sysd.empty:
            fig, ax = plt.subplots(1, 2, figsize=(11, 4))
            for lk, g in sysd.groupby("lookup"):
                g = g.sort_values("threads")
                ax[0].plot(g.threads, g.lookup_t, "o-", label=f"{lk} (omp)")
                ax[1].plot(g.threads, g.imb_lookup, "o-", label=lk)
            b = seq[(seq.method == "systematic") & (seq.N == Nmax)]
            for _, r in b.iterrows():
                ax[0].axhline(r.lookup_t, ls="--", lw=0.8, color="gray")
                ax[0].text(sysd.threads.min(), r.lookup_t, f" seq {r.lookup}", fontsize=8)
            ax[0].set_ylabel("lookup time over the run [s]")
            ax[0].set_yscale("log")
            ax[1].set_ylabel("imbalance  max T_q / mean T_q")
            for a in ax:
                a.set_xlabel("threads")
                thread_axis(a, ts_all)
                a.grid(alpha=0.3)
                a.legend(fontsize=8)
            fig.suptitle(f"Systematic ancestor lookup, {fmtN(Nmax)} (policy={policy})")
            save(fig, outdir, f"lookup_variants_{policy}{tag}.png")

        # (Q4) end-to-end scan time: serial vs parallel scan
        sc = omp[(omp.method == "systematic") & (omp.lookup == "L3")]
        if not sc.empty:
            fig, ax = plt.subplots(figsize=(6, 4))
            for N, g in sc.groupby("N"):
                piv = g.pivot_table(index="threads", columns="scan", values="scan_t")
                if {"seq", "par"} <= set(piv.columns):
                    ax.plot(piv.index, piv["seq"] / piv["par"], "o-", label=fmtN(N))
            ax.axhline(1.0, color="k", lw=0.8)
            thread_axis(ax, ts_all)
            ax.set_xlabel("threads")
            ax.set_ylabel("T_scan(serial) / T_scan(parallel)")
            ax.set_title(f"Parallel scan gain inside the filter (policy={policy})")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
            save(fig, outdir, f"scan_gain_e2e_{policy}{tag}.png")

    if rows:
        pd.DataFrame(rows).to_csv(os.path.join(outdir, f"speedup_table{tag}.csv"), index=False)
        print(f"[plot] wrote {os.path.join(outdir, f'speedup_table{tag}.csv')}")
    if stage_rows:
        path = os.path.join(outdir, f"stage_speedup{tag}.csv")
        pd.DataFrame(stage_rows).to_csv(path, index=False)
        print(f"[plot] wrote {path}")


# ---------------------------------------------------------- micro-benchmark
def resample_bench(df, outdir):
    ts_all = sorted(df.threads.unique())
    # (Q4) scan crossover vs N
    sc = df[(df.op == "scan") & (df.dist == "uniform")]
    piv = sc.pivot_table(index=["threads", "N"], columns="variant", values="median_s").reset_index()
    if {"seq", "par"} <= set(piv.columns):
        fig, ax = plt.subplots(figsize=(6, 4))
        for p, g in piv.groupby("threads"):
            if p == 1:
                continue
            g = g.sort_values("N")
            ax.plot(g.N, g["seq"] / g["par"], "o-", label=f"p={p}")
        ax.axhline(1.0, color="k", lw=0.8)
        ax.set_xscale("log")
        ax.set_xlabel("N")
        ax.set_ylabel("speedup of parallel scan over serial scan")
        ax.set_title("Prefix-scan crossover (micro-benchmark)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
        save(fig, outdir, "scan_crossover.png")

    # (Q3) lookup time + imbalance by weight distribution, largest N
    Nmax = df.N.max()
    lk = df[(df.op == "lookup") & (df.N == Nmax)]
    if not lk.empty:
        dists = sorted(lk.dist.unique())
        fig, ax = plt.subplots(2, len(dists), figsize=(5 * len(dists), 8), squeeze=False)
        for c, d in enumerate(dists):
            g = lk[lk.dist == d]
            for v, h in g.groupby("variant"):
                h = h.sort_values("threads")
                ax[0, c].plot(h.threads, h.median_s, "o-", label=v)
                if "par" in v or v.startswith("L3"):
                    ax[1, c].plot(h.threads, h.imbalance, "o-", label=v)
            ax[0, c].set_title(f"{d} weights, {fmtN(Nmax)}")
            ax[0, c].set_yscale("log")
            ax[0, c].set_ylabel("median time [s]")
            ax[1, c].set_ylabel("imbalance  max T_q / mean T_q")
            for r in range(2):
                thread_axis(ax[r, c], ts_all)
                ax[r, c].set_xlabel("threads")
                ax[r, c].grid(alpha=0.3)
                ax[r, c].legend(fontsize=7)
        save(fig, outdir, "lookup_microbench.png")


# ----------------------------------------------------------------- accuracy
TRAJ_ORDER = ["cv", "u", "heart"]


def with_traj(df):
    """CSV files written before the --traj option have no traj column: they are cv."""
    if "traj" not in df.columns:
        df = df.assign(traj="cv")
    return df


def ordered_trajs(df):
    t = list(df.traj.unique())
    return [x for x in TRAJ_ORDER if x in t] + sorted(x for x in t if x not in TRAJ_ORDER)


def accuracy(df, outdir):
    df = with_traj(df)
    trajs = ordered_trajs(df)
    fig, axes = plt.subplots(1, len(trajs), figsize=(6.5 * len(trajs), 4), squeeze=False)
    methods = ["multinomial", "systematic"]
    for ax, tr in zip(axes[0], trajs):
        g = df[df.traj == tr]
        data, pos, labels = [], [], []
        for i, N in enumerate(sorted(g.N.unique())):
            for j, mth in enumerate(methods):
                v = g[(g.N == N) & (g.method == mth)].rmse.values
                if len(v):
                    data.append(v)
                    pos.append(i * 3 + j)
                    labels.append(f"{fmtN(N)}\n{mth[:4]}")
        if data:
            ax.boxplot(data, positions=pos)
            ax.set_xticks(pos)
            ax.set_xticklabels(labels, fontsize=8)
        ax.set_ylabel("position RMSE")
        ax.set_title(f"traj={tr}: RMSE over {g.seed.nunique()} seeds")
        ax.grid(alpha=0.3, axis="y")
    save(fig, outdir, "rmse_boxplot.png")
    summary = df.groupby(["traj", "method", "N"]).rmse.agg(["median", "mean", "std", "max", "count"])
    summary.to_csv(os.path.join(outdir, "rmse_summary.csv"))
    print(summary)


def read_trace(path):
    """Trace CSV; the optional first comment line holds traj, start and landmarks."""
    meta = {}
    with open(path) as fh:
        first = fh.readline()
    if first.startswith("#"):
        for tok in first[1:].split():
            k, _, v = tok.partition("=")
            meta[k] = v
    d = pd.read_csv(path, comment="#")
    lms = []
    if meta.get("landmarks"):
        lms = [tuple(map(float, p.split(","))) for p in meta["landmarks"].split(";")]
    start = tuple(map(float, meta["start"].split(","))) if "start" in meta else None
    return d, meta.get("traj"), start, lms


def trace(dirpath, outdir):
    """One figure per trajectory: truth + estimate + landmarks, and ESS over time.
    Uses the largest-N systematic trace of each shape (trace_<traj>_<method>_N<N>.csv)."""
    files = [f for f in os.listdir(dirpath) if f.startswith("trace_") and f.endswith(".csv")]
    best = {}
    for f in files:
        d, tr, start, lms = read_trace(os.path.join(dirpath, f))
        tr = tr or "cv"
        n = int("".join(ch for ch in f.split("_N")[-1] if ch.isdigit()) or 0) if "_N" in f else 0
        score = (n, "systematic" in f)
        if tr not in best or score > best[tr][0]:
            best[tr] = (score, f, d, start, lms)
    for tr, (_, f, d, start, lms) in best.items():
        fig, ax = plt.subplots(1, 2, figsize=(12, 5))
        ax[0].plot(d.true_x, d.true_y, "k-", lw=2, label="ground truth")
        ax[0].plot(d.est_x, d.est_y, "r.", ms=3, label="estimate")
        if start:
            ax[0].plot(*start, "g*", ms=14, label="start")
        if lms:
            lx, ly = zip(*lms)
            ax[0].plot(lx, ly, "b^", ms=9, label="landmarks")
        ax[0].set_aspect("equal")
        ax[0].grid(alpha=0.3)
        ax[0].legend(fontsize=8)
        ax[0].set_title(f.replace(".csv", ""))
        ax[1].plot(d.t, d.ess, "b-")
        rs = d[d.resampled == 1]
        ax[1].plot(rs.t, rs.ess, "rx", ms=4, label=f"resampled ({len(rs)}/{len(d)})")
        ax[1].set_yscale("log")
        ax[1].set_xlabel("t")
        ax[1].set_ylabel("ESS")
        ax[1].legend()
        save(fig, outdir, f"trajectory_{tr}.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results")
    a = ap.parse_args()
    outdir = os.path.join(a.dir, "figs")
    os.makedirs(outdir, exist_ok=True)
    d = load(os.path.join(a.dir, "e2e.csv"))
    if d is not None and not d.empty:
        d = with_traj(d)
        trajs = ordered_trajs(d)
        for tr in trajs:  # never mix shapes in one speedup figure
            e2e(d[d.traj == tr], outdir, "" if len(trajs) == 1 else f"_{tr}")
    for name, fn in (("resample.csv", resample_bench), ("accuracy.csv", accuracy)):
        d = load(os.path.join(a.dir, name))
        if d is not None and not d.empty:
            fn(d, outdir)
    trace(a.dir, outdir)


if __name__ == "__main__":
    main()
