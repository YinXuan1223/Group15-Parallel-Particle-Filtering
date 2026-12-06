#!/usr/bin/env python3
"""Figures for the step-by-step presentation:  results/steps.csv -> results/figs/

  python3 plot_steps.py                     # reads results/steps.csv
  python3 plot_steps.py --csv results/steps_p6.csv
  python3 plot_steps.py --csv results/steps_N*.csv   # several N: one subfolder each + fig5_compare_N.png
  python3 plot_steps.py --csv results/steps_N*.csv --scaling results/scaling_N1e5.csv \
      --accuracy ../results/accuracy.csv --acc-N 1e5  # + fig6 (RMSE) and fig7 (thread scaling)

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
MAIN = ["S0", "S1", "S2", "S3", "S4", "S5", "S6", "S7"]  # main line, one change per step
# The step each step is compared with, and the stage that step changes.
PREV = {"S1": "S0", "S2": "S1", "S3": "S2", "S4": "S3", "S5": "S4", "S6": "S5", "S7": "S6",
        "B6-L1": "S5", "B6-M": "S5", "B7-M": "B6-M"}
CHANGED = {"S1": "predict", "S2": "weight", "S3": "normalize", "S4": "scan_t", "S5": "sample",
           "S6": "lookup_t", "S7": "gather", "B6-L1": "lookup_t", "B6-M": "lookup_t",
           "B7-M": "gather"}
ACT1 = ["S0", "S1", "S2", "S3"]
ACT2 = ["S3", "S4"]
LOOKUP_ALTS = ["S5", "B6-L1", "B6-M", "S6"]  # S5 = L2 serial merge walk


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
    # Per step: which stage it changed, how much of the previous step's time that
    # stage took (why it is worth changing), how much faster the stage got, how
    # much faster the whole step got, and the Amdahl bound for that stage share.
    for col in ["prev_step", "changed_stage"]:
        m[col] = ""
    for col in ["prev_share", "stage_speedup", "gain_vs_prev", "amdahl_bound"]:
        m[col] = float("nan")
    for k in m.index:
        pk, st = PREV.get(k), CHANGED.get(k)
        if pk not in m.index:
            continue
        m.loc[k, "prev_step"] = pk
        m.loc[k, "gain_vs_prev"] = m.loc[pk, "total_ms"] / m.loc[k, "total_ms"]
        if st:
            share = m.loc[pk, st + "_ms"] / m.loc[pk, "total_ms"]
            m.loc[k, "changed_stage"] = st
            m.loc[k, "prev_share"] = share
            m.loc[k, "stage_speedup"] = m.loc[pk, st + "_ms"] / m.loc[k, st + "_ms"]
            m.loc[k, "amdahl_bound"] = 1.0 / (1.0 - share)  # stage time -> 0
    return m


def main_line(m):
    return [s for s in MAIN if s in m.index]


def stacked(ax, m, steps, annotate_base=None, visible=None):
    """Stacked stage times per step. visible=k draws only the first k bars but keeps
    the x positions and y range of all of them (for build-up slides)."""
    steps = [s for s in steps if s in m.index]
    vis = len(steps) if visible is None else visible
    full = [sum(max(m.loc[k, s + "_ms"], 0.0) for s in STAGES + ["other"]) for k in steps]
    bottom = [0.0] * len(steps)
    for s in STAGES + ["other"]:
        vals = [max(m.loc[k, s + "_ms"], 0.0) if i < vis else 0.0 for i, k in enumerate(steps)]
        ax.bar(steps, vals, bottom=bottom, color=COLOR[s], label=lab(s), edgecolor="white", lw=0.5)
        bottom = [b + v for b, v in zip(bottom, vals)]
    if annotate_base is not None:
        for i, k in enumerate(steps[:vis]):
            newest = visible is not None and i == vis - 1
            ax.text(i, bottom[i], f"{m.loc[k, 'total_ms']:.2f} ms\n{annotate_base / m.loc[k, 'total_ms']:.1f}×",
                    ha="center", va="bottom", fontsize=9 if newest else 8,
                    fontweight="bold" if newest else "normal")
    if visible is not None:
        for i, t in enumerate(ax.get_xticklabels()):
            t.set_color("black" if i < vis else "#BBBBBB")
    ax.set_ylabel("time per filter step [ms]")
    ax.set_ylim(0, max(full) * 1.22)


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
    steps = main_line(m)
    fig, ax = plt.subplots(figsize=(max(7, 0.9 * len(steps) + 2), 4.5))
    stacked(ax, m, steps, annotate_base=m.loc[steps[0], "total_ms"])
    ax.set_title(f"Step-by-step acceleration (N={int(m.N.iloc[0]):,}, p={int(m.threads.max())})")
    ax.legend(fontsize=8, ncol=2, loc="upper right")
    save(fig, outdir, "fig1_all_steps.png")


def fig_reveal(m, outdir):
    """fig1 as a build-up series: slide k shows steps 1..k, same axes on every slide."""
    steps = main_line(m)
    sub = os.path.join(outdir, "reveal")
    os.makedirs(sub, exist_ok=True)
    for k in range(1, len(steps) + 1):
        fig, ax = plt.subplots(figsize=(max(7, 0.9 * len(steps) + 2), 4.5))
        stacked(ax, m, steps, annotate_base=m.loc[steps[0], "total_ms"], visible=k)
        cur = steps[k - 1]
        ax.set_title(f"{cur}: {m.loc[cur, 'desc']}   (N={int(m.N.iloc[0]):,}, "
                     f"p={int(m.threads.max())})")
        ax.legend(fontsize=8, ncol=2, loc="upper right")
        save(fig, sub, f"fig1_reveal_{k:02d}_{cur}.png")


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


def fig_lookup(m, outdir):
    """The lookup alternatives at the same point of the pipeline (all after S5)."""
    steps = [s for s in LOOKUP_ALTS if s in m.index]
    if len(steps) < 2:
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.2))
    short = {"multinomial": "multi", "systematic": "sys"}
    names = [f"{k}\n{short[m.loc[k, 'method']]} + {m.loc[k, 'lookup']}" for k in steps]
    lk = [m.loc[k, "lookup_t_ms"] for k in steps]
    bars = a1.bar(names, lk, color=COLOR["lookup_t"])
    for b, k in zip(bars, steps):
        txt = "serial" if "lookup" not in m.loc[k, "par_stages"] else f"imb {m.loc[k, 'imb_lookup']:.2f}"
        a1.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{m.loc[k, 'lookup_t_ms']:.3g} ms\n{txt}",
                ha="center", va="bottom", fontsize=8)
    a1.set_ylim(0, max(lk) * 1.25)
    a1.set_ylabel("lookup time per filter step [ms]")
    a1.set_title("ancestor lookup (gather still serial)")
    tot = [m.loc[k, "total_ms"] for k in steps]
    ref = m.loc["S5", "total_ms"] if "S5" in m.index else None
    bars = a2.bar(names, tot, color="#888888")
    for b, k in zip(bars, steps):
        txt = f"{m.loc[k, 'total_ms']:.3g} ms"
        if ref and k != "S5":
            txt += f"\n{ref / m.loc[k, 'total_ms']:.2f}× vs S5"
        a2.text(b.get_x() + b.get_width() / 2, b.get_height(), txt, ha="center", va="bottom", fontsize=8)
    a2.set_ylim(0, max(tot) * 1.25)
    a2.set_ylabel("total time per filter step [ms]")
    a2.set_title("end-to-end")
    save(fig, outdir, "fig4_lookup_alternatives.png")


def fig_gather(m, outdir):
    """Gather on sorted (systematic) vs random (multinomial) ancestors, serial vs parallel."""
    pairs = [(name, a, b) for name, a, b in (("systematic\n(sorted ancestors)", "S6", "S7"),
                                            ("multinomial\n(random ancestors)", "B6-M", "B7-M"))
             if a in m.index and b in m.index]
    if not pairs:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    w = 0.38
    top = 0.0
    for i, (name, a, b) in enumerate(pairs):
        for j, (k, kind) in enumerate(((a, "serial"), (b, "parallel"))):
            v = m.loc[k, "gather_ms"]
            top = max(top, v)
            ax.bar(i + (j - 0.5) * w, v, w, color=COLOR["gather"], alpha=0.5 if j == 0 else 1.0,
                   label=f"{kind} gather" if i == 0 else None, edgecolor="k", lw=0.5)
            ax.text(i + (j - 0.5) * w, v, f"{v:.3g} ms", ha="center", va="bottom", fontsize=8)
        ax.text(i, -0.08 * top, f"parallel: {m.loc[a, 'gather_ms'] / m.loc[b, 'gather_ms']:.2f}×",
                ha="center", va="top", fontsize=9, fontweight="bold")
    ax.set_ylim(-0.18 * top, top * 1.2)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_xticks(range(len(pairs)))
    ax.set_xticklabels([p[0] for p in pairs])
    ax.set_ylabel("gather time per filter step [ms]")
    ax.set_title("gather: memory access pattern and parallelism")
    ax.legend(fontsize=8)
    save(fig, outdir, "fig4b_gather.png")


def fig_step_gains(m, outdir):
    """Why each step, and what it buys: the stage's share of the previous step's
    time, the stage's own speedup, and the end-to-end gain of the step."""
    steps = [s for s in main_line(m) if s != "S0" and pd.notna(m.loc[s, "gain_vs_prev"])]
    if not steps:
        return
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.2))
    names = [f"{k}\n{lab(m.loc[k, 'changed_stage'])}" for k in steps]
    share = [100 * m.loc[k, "prev_share"] for k in steps]
    bars = a1.bar(names, share, color=[COLOR[m.loc[k, "changed_stage"]] for k in steps])
    for b, v in zip(bars, share):
        a1.text(b.get_x() + b.get_width() / 2, v, f"{v:.1f}%", ha="center", va="bottom", fontsize=8)
    a1.set_ylim(0, max(share) * 1.15)
    a1.set_ylabel("share of the previous step's time [%]")
    a1.set_title("before the step: how much time the stage takes")
    a1.tick_params(axis="x", labelsize=8)
    x = range(len(steps))
    sp = [m.loc[k, "stage_speedup"] for k in steps]
    gn = [m.loc[k, "gain_vs_prev"] for k in steps]
    a2.bar([i - 0.2 for i in x], sp, 0.4, label="stage speedup", color="#4C72B0")
    a2.bar([i + 0.2 for i in x], gn, 0.4, label="end-to-end gain of the step", color="#DD8452")
    for i, (u, v) in enumerate(zip(sp, gn)):
        a2.text(i - 0.2, u, f"{u:.1f}×", ha="center", va="bottom", fontsize=7)
        a2.text(i + 0.2, v, f"{v:.2f}×", ha="center", va="bottom", fontsize=7)
    a2.axhline(1, color="k", lw=0.8)
    a2.set_xticks(list(x))
    a2.set_xticklabels(names)
    a2.set_ylabel("T(before) / T(after)")
    a2.set_title("after the step")
    a2.tick_params(axis="x", labelsize=8)
    a2.legend(fontsize=8)
    fig.suptitle(f"What each step buys (N={int(m.N.iloc[0]):,}, p={int(m.threads.max())})")
    save(fig, outdir, "fig2b_step_gains.png")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", nargs="+", default=["results/steps.csv"],
                    help="one or more CSVs (they are concatenated; several N -> one subfolder each)")
    ap.add_argument("--outdir", default=None)
    ap.add_argument("--scaling", default=None,
                    help="CSV of the thread-scaling job (submit_steps.sh) -> fig7_thread_scaling.png")
    ap.add_argument("--accuracy", default=None,
                    help="the main experiment's accuracy.csv -> fig6_rmse_N<acc-N>.png")
    ap.add_argument("--acc-N", default="1e5", help="N used from accuracy.csv (default 1e5)")
    args = ap.parse_args()
    outdir = args.outdir or os.path.join(os.path.dirname(args.csv[0]) or ".", "figs")
    os.makedirs(outdir, exist_ok=True)

    paths = [p for p in args.csv if os.path.exists(p)]
    for p in set(args.csv) - set(paths):
        print(f"[plot] skip (missing): {p}")
    if paths:
        df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
        Ns = sorted(df.N.unique())
        if len(Ns) == 1:
            plot_one(df, outdir)
        else:
            summaries = {}
            for N in Ns:
                sub = os.path.join(outdir, f"N{fmtN(N)}")
                os.makedirs(sub, exist_ok=True)
                print(f"\n===== N = {fmtN(N)}  -> {sub}")
                summaries[N] = plot_one(df[df.N == N], sub)
            fig_compare_N(summaries, outdir)
    if args.accuracy:
        fig_accuracy(pd.read_csv(args.accuracy), int(float(args.acc_N)), outdir)
    if args.scaling:
        fig_scaling(pd.read_csv(args.scaling), outdir)


def fig_accuracy(acc, N, outdir):
    """Paired RMSE comparison (same seed = same observations) at one N."""
    if "traj" in acc.columns:
        acc = acc[acc.traj == "cv"]
    a = acc[acc.N == N]
    if a.empty:
        print(f"[plot] accuracy: no rows for N={N}; available N = {sorted(acc.N.unique())}")
        return
    p = a.pivot_table(index="seed", columns="method", values="rmse", aggfunc="median").dropna()
    if not {"multinomial", "systematic"} <= set(p.columns):
        print("[plot] accuracy: need both multinomial and systematic rows")
        return
    diff = p.systematic - p.multinomial
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.2), gridspec_kw={"width_ratios": [1, 1.2]})
    for _, r in p.iterrows():
        a1.plot([0, 1], [r.multinomial, r.systematic], "-", color="#CCCCCC", lw=0.8, zorder=1)
    a1.boxplot([p.multinomial, p.systematic], positions=[0, 1], widths=0.4,
               medianprops=dict(color="k"), zorder=2)
    a1.set_xticks([0, 1])
    a1.set_xticklabels(["multinomial", "systematic"])
    a1.set_ylabel("position RMSE")
    a1.set_title(f"RMSE over {len(p)} seeds (N={fmtN(N)}; lines = same seed)")
    a2.axhline(0, color="k", lw=0.8)
    a2.plot(range(len(diff)), diff.values, "o", color="#4C72B0")
    a2.set_xticks(range(len(diff)))
    a2.set_xticklabels([str(int(s)) for s in diff.index], fontsize=7)
    a2.set_xlabel("seed")
    a2.set_ylabel("RMSE(systematic) − RMSE(multinomial)")
    rel = diff.median() / p.multinomial.median() * 100
    txt = f"median diff {diff.median():+.4f} ({rel:+.2f}%)"
    try:
        from scipy.stats import wilcoxon
        txt += f",  Wilcoxon p = {wilcoxon(diff).pvalue:.2f}"
    except Exception:  # scipy missing, or all differences zero
        pass
    a2.set_title(txt, fontsize=10)
    pol = a.policy.iloc[0] if "policy" in a.columns else "?"
    fig.suptitle(f"Does switching to systematic resampling cost accuracy?  (policy={pol}, cv)")
    save(fig, outdir, f"fig6_rmse_N{fmtN(N)}.png")
    print(f"[plot] accuracy N={fmtN(N)}: {txt}")


def fig_scaling(df, outdir):
    """Thread scaling of the final version S7, against itself at p=1 and S0."""
    T = df["T"].iloc[0]
    fin = df[df.step == "S7"].groupby("threads").total.median().sort_index() / T * 1e3
    if fin.empty:
        print("[plot] scaling: no S7 rows")
        return
    ref = df[df.step == "S0"].groupby("step").total.median() / T * 1e3
    ps = list(fin.index)
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    rows = {"threads": ps, "S7_ms": fin.values}
    lines = []
    if 1 in fin.index:
        lines.append(("vs S7 at p=1 (same code, 1 thread)", fin.loc[1] / fin, "o-"))
    if "S0" in ref:
        lines.append(("vs S0 (best sequential: systematic + L2)", ref["S0"] / fin, "s-"))
    # End-of-line labels, nudged apart vertically when two lines end close together.
    ends = sorted(((sp.values[-1], i) for i, (_, sp, _) in enumerate(lines)))
    nudge = {i: 10 * (rank - (len(ends) - 1) / 2) for rank, (_, i) in enumerate(ends)}
    for i, (label, sp, fmt) in enumerate(lines):
        ax.plot(ps, sp.values, fmt, label=label)
        ax.annotate(f"{sp.values[-1]:.1f}×", (ps[-1], sp.values[-1]), textcoords="offset points",
                    xytext=(6, nudge[i]), va="center", fontsize=9)
        rows[label.split(" (")[0].replace(" ", "_")] = sp.values.round(3)
    ax.plot(ps, ps, "k--", lw=0.8, label="ideal (p×)")
    if max(ps) > 6:
        ax.axvline(6, color="gray", ls=":", lw=1)
        ax.text(6.15, ax.get_ylim()[1] * 0.97, "6 physical cores\n→ HT beyond", fontsize=8,
                color="gray", va="top")
    ax.set_xticks(ps)
    ax.set_xlabel("threads p")
    ax.set_ylabel("speedup")
    ax.set_title(f"Final version (S7) thread scaling, N={fmtN(df.N.iloc[0])}")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    save(fig, outdir, "fig7_thread_scaling.png")
    path = os.path.join(outdir, "scaling_summary.csv")
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"[plot] wrote {path}")


def fmtN(n):
    """100000 -> '1e5' (powers of ten), otherwise the plain integer."""
    s = str(int(n))
    return f"1e{len(s) - 1}" if s.strip("0") == "1" else s


def fig_compare_N(summaries, outdir):
    """Same steps at several N: cumulative speedup and the gain of each step."""
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 4.5))
    steps = None
    for N, m in summaries.items():
        st = main_line(m)
        steps = st if steps is None or len(st) > len(steps) else steps
        a1.plot(st, m.loc[st, "speedup_vs_S0"], "o-", label=f"N={fmtN(N)} "
                f"(S0 {m.loc['S0', 'total_ms']:.3g} ms/step)" if "S0" in m.index else f"N={fmtN(N)}")
    a1.set_ylabel("speedup vs S0 (all sequential)")
    a1.set_title("cumulative speedup")
    a1.grid(alpha=0.3)
    a1.legend(fontsize=8)
    # Gain of each step over the step before it (> 1: the step helped).
    st = [s for s in steps if s != "S0"]
    w = 0.8 / len(summaries)
    for i, (N, m) in enumerate(summaries.items()):
        vals = [m.loc[s, "gain_vs_prev"] if s in m.index else float("nan") for s in st]
        a2.bar([x + (i - (len(summaries) - 1) / 2) * w for x in range(len(st))], vals, w,
               label=f"N={fmtN(N)}")
    a2.axhline(1.0, color="k", lw=0.8)
    a2.set_xticks(range(len(st)))
    a2.set_xticklabels(st)
    a2.set_ylabel("T(previous step) / T(this step)")
    a2.set_title("gain of each step over the previous step")
    a2.grid(alpha=0.3, axis="y")
    a2.legend(fontsize=8)
    save(fig, outdir, "fig5_compare_N.png")
    rows = []
    for N, m in summaries.items():
        for s in m.index:
            rows.append(dict(N=N, step=s, total_ms=round(m.loc[s, "total_ms"], 4),
                             stage_speedup=round(m.loc[s, "stage_speedup"], 3),
                             speedup_vs_S0=round(m.loc[s, "speedup_vs_S0"], 3),
                             gain_vs_prev=round(m.loc[s, "gain_vs_prev"], 3)))
    path = os.path.join(outdir, "compare_N.csv")
    pd.DataFrame(rows).to_csv(path, index=False)
    print(f"[plot] wrote {path}")


def plot_one(df, outdir):
    m = summarize(df)
    cols =["desc", "method", "lookup", "par_stages", "threads", "total_ms", "q25_ms", "q75_ms",
            "speedup_vs_S0", "prev_step", "changed_stage", "prev_share", "stage_speedup",
            "gain_vs_prev", "amdahl_bound"] + [s + "_ms" for s in STAGES] + ["other_ms", "rmse",
                                                                              "imb_lookup"]
    out_csv = os.path.join(outdir, "steps_summary.csv")
    m[cols].round(4).to_csv(out_csv)
    print(f"[plot] wrote {out_csv}")
    with pd.option_context("display.width", 200, "display.max_columns", 30):
        print(m[["total_ms", "speedup_vs_S0", "changed_stage", "prev_share", "stage_speedup",
                 "gain_vs_prev"]].round(3))
        print(m[[s + "_ms" for s in STAGES] + ["rmse"]].round(3))
    spread = (m.q75_ms - m.q25_ms) / m.total_ms
    if (spread > 0.05).any():
        print("[plot] IQR/median > 5% for:", ", ".join(spread[spread > 0.05].index))

    fig_baseline(m, outdir)
    fig_overview(m, outdir)
    fig_reveal(m, outdir)
    fig_act(m, outdir, ACT1, "fig2_act1_per_particle.png", "Act 1: per-particle loops",
            ["predict", "weight", "normalize"])
    fig_act(m, outdir, ACT2, "fig3_act2_scan.png", "Act 2: prefix-sum CDF", ["scan_t"])
    fig_step_gains(m, outdir)
    fig_lookup(m, outdir)
    fig_gather(m, outdir)
    return m


if __name__ == "__main__":
    main()
