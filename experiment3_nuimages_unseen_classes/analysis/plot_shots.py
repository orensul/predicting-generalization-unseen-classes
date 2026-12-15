"""How the results of experiment 3 depend on k, the number of labelled crops per unseen class given to the probe.

  python plot_shots.py            (EXP3_DATASET=nuscenes: the nuScenes results)
Reads ../results/runs/*.json and ../results/controls.csv (analysis/controls.py). Writes, for every architecture <arch>,
  ../results/shots_accuracy_<arch>.png / .csv     unseen-class accuracy against k: trained encoders, untrained network, raw pixels
  ../results/shots_selection_<arch>.png / .csv    selection accuracy of every selector against k, with the ceiling
and ../results/shots_selection.png / .csv for all architectures together (pairs inside an architecture).
"""
import os
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np, pandas as pd
import analyze as A

RES = A.RESULTS; K = A.SHOTS
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.titlesize": 11, "axes.titlecolor": INK, "axes.titleweight": "bold", "axes.titlelocation": "left"})
SPLIT_NAME = dict(S1="S1 (random, dev)", S2="S2 (random)", S3="S3 (new type)")


def xaxis(ax):
    ax.set_xscale("log"); ax.set_xticks(K); ax.set_xticklabels([f"{k:,}" for k in K], fontsize=8); ax.minorticks_off()
    ax.set_xlabel("labelled crops per unseen class (k)")


def accuracy_figure(arch):
    rows = []
    for k in K:
        df = A.load(f"shot{k}", arch)
        for sp, g in df.groupby("split"):
            m = g.groupby("tag").truth.mean()
            rows.append(dict(split=sp, k=k, trained_mean=m.mean(), trained_lowest=m.min(), trained_highest=m.max(),
                             sd_between_settings=m.std(), sd_between_seeds=g.seed_sd.iloc[0]))
    t = pd.DataFrame(rows)
    c = pd.read_csv(f"{RES}/controls.csv").groupby(["split", "control"])[[f"shot{k}" for k in K]].mean()
    for name, col in [(f"untrained {arch}", "untrained"), ("raw pixels", "raw_pixels")]:
        t[col] = [c.loc[(r.split, name), f"shot{r.k}"] for r in t.itertuples()]
    t.round(2).to_csv(f"{RES}/shots_accuracy_{arch}.csv", index=False)
    sps = sorted(t.split.unique()); fig, axes = plt.subplots(1, len(sps), figsize=(4.6 * len(sps), 3.9), sharey=True)
    for ax, sp in zip(np.atleast_1d(axes), sps):
        d = t[t.split == sp]
        ax.fill_between(d.k, d.trained_lowest, d.trained_highest, color=BLUE, alpha=0.18, linewidth=0)
        for col, color, mk, lab in [("trained_mean", BLUE, "o", "trained encoders"), ("untrained", ORANGE, "s", "untrained network"), ("raw_pixels", AQUA, "^", "raw pixels")]:
            ax.plot(d.k, d[col], color=color, linewidth=2, marker=mk, markersize=5, label=lab)
            ax.annotate(lab, (d.k.iloc[-1], d[col].iloc[-1]), xytext=(-4, -14 if col == "raw_pixels" else 8), textcoords="offset points",
                        ha="right", fontsize=8.5, color=INK)
        ax.axhline(20, color=AXIS, linewidth=1, linestyle=(0, (3, 3))); ax.annotate("chance", (K[0], 20), xytext=(0, 3), textcoords="offset points", fontsize=8, color=INK2)
        ax.set_title(SPLIT_NAME.get(sp, sp)); xaxis(ax); ax.set_ylim(15, 95)
    np.atleast_1d(axes)[0].set_ylabel("unseen-class balanced accuracy (%)")
    fig.suptitle(f"{arch} on {A.DATASET}: unseen-class accuracy by number of labelled examples (band: lowest to highest of the 24 settings)",
                 x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(f"{RES}/shots_accuracy_{arch}.png", dpi=160); plt.close(fig)
    return t


def selection_figure(arch=None):
    name = f"shots_selection_{arch}" if arch else "shots_selection"
    SEL = [("seen_test_acc", "Seen-class accuracy (baseline)", BLUE, "o"), ("PR", "Participation ratio", ORANGE, "s"),
           ("PR_class", "Per-class participation ratio", AQUA, "^"), ("RankMe", "RankMe", YELLOW, "D"),
           ("NumRank_class", "Per-class numerical rank", MAGENTA, "v"), ("NC1", "NC1", GREEN, "P")]
    scopes = [("S2 (random)", ["S2"]), ("S3 (new type)", ["S3"]), ("S2 + S3 (test)", ["S2", "S3"])]
    rows = []
    for k in K:
        df = A.load(f"shot{k}", arch); p = A.pairs(df, "enc"); p = p[p.same_arch]
        s1 = p[(p.split == "S1") & p.counted & ~p.same_setting]
        sign = {m: 1 for m in A.MARKERS + ["ceiling"]}; sign["NC1"] = 1 if len(s1) and A.sel_acc(s1, "NC1", 1) >= 50 else -1
        p = p[p.counted & ~p.same_setting]
        for sc, sp in scopes:
            q = p[p.split.isin(sp)]
            if not len(q): continue
            row = dict(scope=sc, k=k, pairs=len(q), nc1_direction="higher" if sign["NC1"] > 0 else "lower")
            row.update({m: A.sel_acc(q, m, sign[m]) for m in A.MARKERS + ["ceiling"]}); rows.append(row)
    t = pd.DataFrame(rows); t.round(1).to_csv(f"{RES}/{name}.csv", index=False)
    fig, axes = plt.subplots(1, len(scopes), figsize=(4.6 * len(scopes), 4.4), sharey=True)
    for ax, (sc, _) in zip(axes, scopes):
        d = t[t.scope == sc]
        ax.axhline(50, color=AXIS, linewidth=1, linestyle=(0, (3, 3)))
        ax.plot(d.k, d.ceiling, color=INK2, linewidth=1.5, linestyle=(0, (5, 2)), label="Ceiling (truth from other seeds)")
        for m, lab, color, mk in SEL: ax.plot(d.k, d[m], color=color, linewidth=2, marker=mk, markersize=5, label=lab)
        ax.set_title(sc); xaxis(ax); ax.set_ylim(0, 102)
    axes[0].set_ylabel("pairwise selection accuracy (%)"); axes[0].annotate("chance", (K[0], 50), xytext=(0, 3), textcoords="offset points", fontsize=8, color=INK2)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False, fontsize=9, labelcolor=INK)
    fig.suptitle(f"{arch or 'All architectures'} on {A.DATASET}: selection accuracy of each selector, by number of labelled examples per unseen class", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0.11, 1, 0.95)); fig.savefig(f"{RES}/{name}.png", dpi=160); plt.close(fig)
    return t


if __name__ == "__main__":
    archs = sorted(A.load("shot5").arch.unique())
    for arch in archs: accuracy_figure(arch); selection_figure(arch)
    if len(archs) > 1: print(selection_figure().round(1).to_string(index=False))
