#!/usr/bin/env python3
"""Figures for E8 (load-balanced lookups L3d / L4 vs L3), from
  results/balance_resample*.csv  (bench_resample --set balance)
  results/balance_e2e*.csv       (pf_main, systematic, --lookup L3|L3d|L4)
into results/figs/balance_*.png and results/figs/balance_summary*.csv.

  python3 scripts/plot_balance.py                  # uses results/
  python3 scripts/plot_balance.py --dir xyz --N 1e6 --chunks 16
"""
import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

DISTS = ["uniform", "peaked", "skewed", "gap"]
COLOR = {"L2": "gray", "L3": "#C44E52", "L3d": "#4C72B0", "L4": "#55A868"}
CHUNK_COLORS = ["#8172B3", "#4C72B0", "#64B5CD", "#2A3F5F"]


def load(pattern):
    files = sorted(f for f in glob.glob(pattern) if os.path.getsize(f) > 0)
    if not files:
        print(f"[balance] skip (no files): {pattern}")
        return None
    print(f"[balance] {pattern}: {', '.join(os.path.basename(f) for f in files)}")
    return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)


def save(fig, outdir, name):
    path = os.path.join(outdir, name)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[balance] wrote {path}")


def fmtN(n):
    s = str(int(n))
    return f"1e{len(s) - 1}" if s.strip("0") == "1" else f"{int(n):.0e}".replace("+0", "")


def thread_axis(ax, ts):
    ax.set_xscale("log", base=2)
    ax.set_xticks(ts)
    ax.set_xticklabels([str(int(t)) for t in ts])
    ax.minorticks_off()


def family(variant):
    """'L3d16-systematic' -> ('L3d', 16); 'L4-systematic' -> ('L4', None)."""
    v = variant.split("-")[0]
    if v.startswith("L3d"):
        return "L3d", int(v[3:])
    return v, None


# ------------------------------------------------------------ micro-benchmark
def micro(df, outdir, N_pick, chunk_pick):
    df = df[df.op == "lookup"].copy()
    fam = df.variant.map(family)
    df["fam"] = [f for f, _ in fam]
    df["chunks"] = [c for _, c in fam]
    df = df.groupby(["dist", "N", "threads", "fam", "chunks", "variant"], dropna=False,
                    as_index=False)[["median_s", "imbalance"]].median()
    # L2 is serial: its reference is the 1-thread run (any thread count works, but
    # with p threads running the 1-thread measurement avoids frequency differences).
    l2 = df[(df.fam == "L2") & (df.threads == 1)].set_index(["dist", "N"]).median_s
    l3 = df[df.fam == "L3"].set_index(["dist", "N", "threads"]).median_s
    df["speedup_vs_L2"] = [l2.get((d, n), float("nan")) / t
                           for d, n, t in zip(df.dist, df.N, df.median_s)]
    df["speedup_vs_L3"] = [l3.get((d, n, p), float("nan")) / t
                           for d, n, p, t in zip(df.dist, df.N, df.threads, df.median_s)]
    df.sort_values(["dist", "N", "variant", "threads"]).round(6).to_csv(
        os.path.join(outdir, "balance_summary_micro.csv"), index=False)
    print("[balance] wrote balance_summary_micro.csv")

    dists = [d for d in DISTS if d in set(df.dist)]
    Ns = sorted(df.N.unique())
    N0 = N_pick if N_pick in Ns else Ns[-1] if 1_000_000 not in Ns else 1_000_000
    chunk_list = sorted(c for c in df.chunks.dropna().unique())
    c0 = chunk_pick if chunk_pick in chunk_list else (chunk_list[len(chunk_list) // 2] if chunk_list else None)
    ts = sorted(df[df.fam != "L2"].threads.unique())

    def pick(sub, fam, chunks=None):
        h = sub[sub.fam == fam]
        if fam == "L3d":
            h = h[h.chunks == chunks]
        return h.sort_values("threads")

    # (1) time + imbalance vs threads at N0
    fig, ax = plt.subplots(2, len(dists), figsize=(4.6 * len(dists), 7.5), squeeze=False)
    for c, d in enumerate(dists):
        sub = df[(df.dist == d) & (df.N == N0)]
        ref = l2.get((d, N0))
        for fam, label in [("L3", "L3 (static blocks)"), ("L3d", f"L3d (dynamic, {c0}/thread)"),
                           ("L4", "L4 (Merge Path)")]:
            h = pick(sub, fam, c0)
            if h.empty:
                continue
            ax[0, c].plot(h.threads, h.median_s * 1e3, "o-", color=COLOR[fam], label=label)
            ax[1, c].plot(h.threads, h.imbalance, "o-", color=COLOR[fam], label=label)
        if ref is not None:
            ax[0, c].axhline(ref * 1e3, ls="--", color=COLOR["L2"], lw=1, label="L2 serial (1 thread)")
        ax[1, c].axhline(1.0, color="k", lw=0.6)
        lo, hi = ax[0, c].get_ylim()
        if lo > 0 and hi / lo > 10:  # log axis only when it spans a decade (else no tick labels)
            ax[0, c].set_yscale("log")
        else:
            ax[0, c].set_ylim(bottom=0)
        ax[0, c].set_title(f"{d} weights, N={fmtN(N0)}")
        ax[0, c].set_ylabel("median time [ms]")
        ax[1, c].set_ylabel("imbalance  max T_q / mean T_q")
        for r in range(2):
            thread_axis(ax[r, c], ts)
            ax[r, c].set_xlabel("threads")
            ax[r, c].grid(alpha=0.3)
        ax[0, c].legend(fontsize=7)
    save(fig, outdir, f"balance_threads_N{fmtN(N0)}.png")

    # (2) speedup over serial L2 vs N, for two thread counts
    prow = [p for p in (6, 12) if p in ts] or ts[-1:]
    fig, ax = plt.subplots(len(prow), len(dists), figsize=(4.6 * len(dists), 3.8 * len(prow)),
                           squeeze=False)
    for r, p in enumerate(prow):
        for c, d in enumerate(dists):
            sub = df[(df.dist == d) & (df.threads == p)]
            for fam in ["L3", "L3d", "L4"]:
                h = sub[sub.fam == fam]
                if fam == "L3d":
                    h = h[h.chunks == c0]
                h = h.sort_values("N")
                if not h.empty:
                    ax[r, c].plot(h.N, h.speedup_vs_L2, "o-", color=COLOR[fam],
                                  label=fam if fam != "L3d" else f"L3d ({c0}/thread)")
            ax[r, c].axhline(p, ls=":", color="k", lw=0.8, label=f"ideal = {p}")
            ax[r, c].axhline(1, color="k", lw=0.6)
            ax[r, c].set_xscale("log")
            ax[r, c].set_title(f"{d} weights, {p} threads")
            ax[r, c].set_xlabel("N")
            ax[r, c].set_ylabel("speedup over serial L2")
            ax[r, c].grid(alpha=0.3)
            ax[r, c].legend(fontsize=7)
    save(fig, outdir, "balance_speedup_vs_N.png")

    # (3) L3d chunk granularity at N0
    if chunk_list:
        fig, ax = plt.subplots(1, len(dists), figsize=(4.6 * len(dists), 3.8), squeeze=False)
        for c, d in enumerate(dists):
            sub = df[(df.dist == d) & (df.N == N0)]
            for k, ch in enumerate(chunk_list):
                h = pick(sub, "L3d", ch)
                ax[0, c].plot(h.threads, h.speedup_vs_L2, "o-", color=CHUNK_COLORS[k % 4],
                              label=f"L3d, {int(ch)} chunks/thread")
            for fam in ["L3", "L4"]:
                h = pick(sub, fam)
                ax[0, c].plot(h.threads, h.speedup_vs_L2, "s--", color=COLOR[fam], lw=1, label=fam)
            ax[0, c].set_title(f"{d} weights, N={fmtN(N0)}")
            ax[0, c].set_xlabel("threads")
            ax[0, c].set_ylabel("speedup over serial L2")
            thread_axis(ax[0, c], ts)
            ax[0, c].grid(alpha=0.3)
            ax[0, c].legend(fontsize=7)
        save(fig, outdir, f"balance_chunks_N{fmtN(N0)}.png")

    # console table: speedup over L2 at N0 (and imbalance in brackets)
    print(f"\n[balance] speedup over serial L2 [imbalance], N={fmtN(N0)}")
    for d in dists:
        print(f"  {d}")
        sub = df[(df.dist == d) & (df.N == N0)]
        for v in sorted(sub[sub.fam != "L2"].variant.unique(), key=lambda s: (family(s)[0], family(s)[1] or 0)):
            h = sub[sub.variant == v].sort_values("threads")
            cells = "  ".join(f"{p:>2}:{s:5.2f}[{i:4.2f}]" for p, s, i in zip(h.threads, h.speedup_vs_L2, h.imbalance))
            print(f"    {v.split('-')[0]:<6} {cells}")


# -------------------------------------------------------------- end-to-end
def e2e(df, outdir):
    keys = ["mode", "lookup", "policy", "N", "threads"]
    m = df[df.method == "systematic"].groupby(keys, as_index=False)[
        ["total", "lookup_t", "imb_lookup", "resample_count", "rmse"]].median()
    seq = m[m["mode"] == "seq"].set_index(["policy", "N"])
    omp = m[m["mode"] == "omp"].copy()
    omp["lookup_speedup"] = [seq.lookup_t.get((po, n), float("nan")) / t
                             for po, n, t in zip(omp.policy, omp.N, omp.lookup_t)]
    omp["total_speedup"] = [seq.total.get((po, n), float("nan")) / t
                            for po, n, t in zip(omp.policy, omp.N, omp.total)]
    omp["lookup_share"] = omp.lookup_t / omp.total
    omp.round(6).to_csv(os.path.join(outdir, "balance_summary_e2e.csv"), index=False)
    print("[balance] wrote balance_summary_e2e.csv")
    ts = sorted(omp.threads.unique())
    for policy in sorted(omp.policy.unique()):
        o = omp[omp.policy == policy]
        Ns = sorted(o.N.unique())
        fig, ax = plt.subplots(len(Ns), 3, figsize=(14, 3.8 * len(Ns)), squeeze=False)
        for r, N in enumerate(Ns):
            for lk in ["L3", "L3d", "L4"]:
                h = o[(o.N == N) & (o.lookup == lk)].sort_values("threads")
                if h.empty:
                    continue
                ax[r, 0].plot(h.threads, h.lookup_speedup, "o-", color=COLOR[lk], label=lk)
                ax[r, 1].plot(h.threads, h.imb_lookup, "o-", color=COLOR[lk], label=lk)
                ax[r, 2].plot(h.threads, h.total_speedup, "o-", color=COLOR[lk], label=lk)
            ax[r, 0].set_ylabel("lookup speedup over seq L2")
            ax[r, 1].set_ylabel("imb_lookup (mean over resamples)")
            ax[r, 1].axhline(1.0, color="k", lw=0.6)
            ax[r, 2].set_ylabel("end-to-end speedup over seq")
            for c, t in enumerate(["lookup stage", "lookup imbalance", "whole filter"]):
                ax[r, c].set_title(f"{t}, N={fmtN(N)}")
                thread_axis(ax[r, c], ts)
                ax[r, c].set_xlabel("threads")
                ax[r, c].grid(alpha=0.3)
                ax[r, c].legend(fontsize=7)
        fig.suptitle(f"Filter with L3 / L3d / L4 (systematic, parallel scan, policy={policy})")
        save(fig, outdir, f"balance_e2e_{policy}.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="results")
    ap.add_argument("--N", type=float, default=1e6, help="N for the per-thread figures")
    ap.add_argument("--chunks", type=int, default=16, help="L3d chunks/thread shown in the main figures")
    a = ap.parse_args()
    outdir = os.path.join(a.dir, "figs")
    os.makedirs(outdir, exist_ok=True)
    mb = load(os.path.join(a.dir, "balance_resample*.csv"))
    if mb is not None:
        micro(mb, outdir, int(a.N), a.chunks)
    ee = load(os.path.join(a.dir, "balance_e2e*.csv"))
    if ee is not None and "traj" in ee.columns:
        ee = ee[ee.traj == "cv"]  # older runs may include a removed trajectory
    if ee is not None:
        e2e(ee, outdir)


if __name__ == "__main__":
    main()
