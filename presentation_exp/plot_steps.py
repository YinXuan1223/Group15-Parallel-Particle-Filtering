#!/usr/bin/env python3
"""Figures for the step-by-step presentation:  results/steps.csv -> results/figs/

  python3 plot_steps.py                     # reads results/steps.csv
  python3 plot_steps.py --csv results/steps_p6.csv

Times are medians over the repetitions, shown as milliseconds per filter time step
(stage time / T), so the numbers do not depend on T.
"""
import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

STAGES = ["predict", "weight", "normalize", "scan_t", "sample", "lookup_t", "gather"]
LABEL = {"scan_t": "scan (CDF)", "lookup_t": "lookup", "other": "other"}
COLOR = {
    "predict": "#4C72B0", "weight": "#55A868", "normalize": "#8172B2",
    "scan_t": "#C44E52", "sample": "#CCB974", "lookup_t": "#DD8452",
    "gather": "#64B5CD", "other": "#BBBBBB",
}
ACT1 = ["S0", "S1a", "S1b", "S1c"]
ACT2 = ["S1c", "S2"]
ACT3 = ["S2", "S3a", "S3b", "S3c", "S3d", "S3e"]


def lab(s):
    return LABEL.get(s, s)


def save(fig, outdir, name):
    path = os.path.join(outdir, name)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"[plot] wrote {path}")


def summarize(df):
    order = list(dict.fromkeys(df.step))  # order of appearance in the CSV
    num = ["total", "init"] + STAGES + ["rmse", "imb_lookup", "resample_count"]
    med = df.groupby("step")[num].median()
    meta = df.groupby("step")[["desc", "method", "lookup", "par_stages", "threads", "T", "N"]].first()
    m = meta.join(med).loc[order]
    T = m["T"]
    for c in ["total", "init"] + STAGES:
        m[c + "_ms"] = m[c] / T * 1e3
    m["other_ms"] = m.total_ms - m[[s + "_ms" for s in STAGES]].sum(axis=1)  # init, estimate, loop
    m["q25_ms"] = df.groupby("step").total.quantile(0.25).loc[order] / T * 1e3
    m["q75_ms"] = df.groupby("step").total.quantile(0.75).loc[order] / T * 1e3
    base = m.loc["S0", "total_ms"] if "S0" in m.index else m.total_ms.iloc[0]
    m["speedup_vs_S0"] = base / m.total_ms
    prev = m.total_ms.shift(1)
    m["gain_vs_prev"] = prev / m.total_ms
    return m


def stacked(ax, m, steps, annotate_base=None):
    steps = [s for s in steps if s in m.index]
    bottom = [0.0] * len(steps)
    for s in STAGES + ["other"]:
        vals = [max(m.loc[k, s + "_ms"], 0.0) for k in steps]
        ax.bar(steps, vals, bottom=bottom, color=COLOR[s], label=lab(s), edgecolor="white", lw=0.5)
        bottom = [b + v for b, v in zip(bottom, vals)]
    if annotate_base is not None:
        for i, k in enumerate(steps):
            ax.text(i, bottom[i], f"{m.loc[k, 'total_ms']:.2f} ms\n{annotate_base / m.loc[k, 'total_ms']:.1f}×",
                    ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("time per filter step [ms]")
    ax.set_ylim(0, max(bottom) * 1.22)


def fig_baseline(m, outdir):
    if "S0" not in m.index:
        return
    r = m.loc["S0"]
    parts = [(s, r[s + "_ms"]) for s in STAGES + ["other"] if r[s + "_ms"] > 0]
    tot = r.total_ms
    fig, ax = plt.subplots(figsize=(8, 3.4))
    left = 0.0
    for s, v in parts:
        ax.barh([0], [v], left=left, color=COLOR[s], edgecolor="white")
        if v / tot > 0.04:
            ax.text(left + v / 2, 0, f"{lab(s)}\n{100 * v / tot:.0f}%", ha="center", va="center", fontsize=8)
        left += v
    ax.set_yticks([])
    ax.set_xlabel("time per filter step [ms]")
    ax.set_title(f"S0 all sequential (N={int(r.N):,}, {r.method} + {r.lookup}): {tot:.2f} ms / step")
    save(fig, outdir, "fig0_baseline_breakdown.png")


def fig_overview(m, outdir):
    steps = [s for s in m.index if s != "R0"]
    fig, ax = plt.subplots(figsize=(max(7, 0.9 * len(steps) + 2), 4.5))
    stacked(ax, m, steps, annotate_base=m.loc[steps[0], "total_ms"])
    ax.set_title(f"Step-by-step acceleration (N={int(m.N.iloc[0]):,}, p={int(m.threads.max())})")
    ax.legend(fontsize=8, ncol=2, loc="upper right")
    save(fig, outdir, "fig1_all_steps.png")


def fig_act(m, outdir, steps, name, title, focus):
    steps = [s for s in steps if s in m.index]
    if len(steps) < 2:
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.2, 1]})
    stacked(a1, m, steps, annotate_base=m.loc[steps[0], "total_ms"])
    a1.set_title(title + " — total")
    a1.legend(fontsize=7, ncol=2, loc="upper right")
    # Right panel: the stages this act changes, before vs after.
    x = range(len(focus))
    w = 0.8 / len(steps)
    for i, k in enumerate(steps):
        vals = [m.loc[k, s + "_ms"] for s in focus]
        a2.bar([xi + (i - (len(steps) - 1) / 2) * w for xi in x], vals, w, label=k)
    a2.set_xticks(list(x))
    a2.set_xticklabels([lab(s) for s in focus])
    a2.set_ylabel("stage time per filter step [ms]")
    a2.set_title("stages changed in this act")
    a2.legend(fontsize=8)
    save(fig, outdir, name)


def fig_resampling(m, outdir):
    steps = [s for s in ["S3a", "S3b", "S3c", "S3d", "S3e"] if s in m.index]
    if not steps:
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    short = {"multinomial": "multi", "systematic": "sys"}
    names = [f"{k}\n{short[m.loc[k, 'method']]} + {m.loc[k, 'lookup']}" for k in steps]
    lk = [m.loc[k, "lookup_t_ms"] for k in steps]
    bars = a1.bar(names, lk, color=COLOR["lookup_t"])
    for b, k in zip(bars, steps):
        txt = "serial" if "lookup" not in m.loc[k, "par_stages"] else f"imb {m.loc[k, 'imb_lookup']:.2f}"
        a1.text(b.get_x() + b.get_width() / 2, b.get_height(), txt, ha="center", va="bottom", fontsize=8)
    if "R0" in m.index:
        a1.axhline(m.loc["R0", "lookup_t_ms"], ls="--", c="gray", lw=1)
        a1.text(len(steps) - 0.5, m.loc["R0", "lookup_t_ms"], "seq systematic + L2", ha="right",
                va="bottom", fontsize=8, color="gray")
    a1.set_ylabel("lookup time per filter step [ms]")
    a1.set_title("ancestor lookup")
    tot = [m.loc[k, "total_ms"] for k in steps]
    base = m.loc["S0", "total_ms"] if "S0" in m.index else None
    bars = a2.bar(names, tot, color="#888888")
    for b, k in zip(bars, steps):
        s = f"{m.loc[k, 'total_ms']:.2f} ms"
        if base:
            s += f"\n{base / m.loc[k, 'total_ms']:.1f}× vs S0"
        a2.text(b.get_x() + b.get_width() / 2, b.get_height(), s, ha="center", va="bottom", fontsize=8)
    a2.set_ylim(0, max(tot) * 1.25)
    a2.set_ylabel("total time per filter step [ms]")
    a2.set_title("end-to-end")
    save(fig, outdir, "fig4_act3_resampling.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="results/steps.csv")
    ap.add_argument("--outdir", default=None)
    args = ap.parse_args()
    df = pd.read_csv(args.csv)
    outdir = args.outdir or os.path.join(os.path.dirname(args.csv) or ".", "figs")
    os.makedirs(outdir, exist_ok=True)

    m = summarize(df)
    cols = ["desc", "method", "lookup", "par_stages", "threads", "total_ms", "q25_ms", "q75_ms",
            "speedup_vs_S0", "gain_vs_prev"] + [s + "_ms" for s in STAGES] + ["other_ms", "rmse",
                                                                              "imb_lookup"]
    out_csv = os.path.join(outdir, "steps_summary.csv")
    m[cols].round(4).to_csv(out_csv)
    print(f"[plot] wrote {out_csv}")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(m[["total_ms", "speedup_vs_S0", "gain_vs_prev"] + [s + "_ms" for s in STAGES] +
                ["rmse"]].round(3))
    spread = (m.q75_ms - m.q25_ms) / m.total_ms
    if (spread > 0.05).any():
        print("[plot] IQR/median > 5% for:", ", ".join(spread[spread > 0.05].index))

    fig_baseline(m, outdir)
    fig_overview(m, outdir)
    fig_act(m, outdir, ACT1, "fig2_act1_per_particle.png", "Act 1: per-particle loops",
            ["predict", "weight", "normalize"])
    fig_act(m, outdir, ACT2, "fig3_act2_scan.png", "Act 2: prefix-sum CDF", ["scan_t"])
    fig_resampling(m, outdir)


if __name__ == "__main__":
    main()
