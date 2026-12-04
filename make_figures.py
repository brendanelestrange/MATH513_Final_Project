"""Make the figures in figures/ from the CSVs in results/ (no raw data needed).

    python make_figures.py
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from get_regions import HERE, RESULTS_DIR

FIG_DIR = os.path.join(HERE, "figures")
RAW, DETRENDED = "#257de0", "#f47230"
INK, MUTED = "#222222", "#8a8a8a"

plt.rcParams.update({
    "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.titlesize": 11, "axes.titleweight": "bold", "savefig.dpi": 200, "savefig.bbox": "tight",
})


def fisher_mean(r):
    return np.tanh(np.arctanh(np.clip(r, -0.999, 0.999)).mean())


def auc_figure():
    """Per-session AUC, raw vs. detrended PC1, for both comparisons and both regions."""
    df = pd.read_csv(os.path.join(RESULTS_DIR, "engagement_results.csv"))
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 7), sharey=True)
    tests = (("engaged", "Engaged vs. missed"), ("correct", "Correct vs. wrong"))
    for i, (test, label) in enumerate(tests):
        for j, region in enumerate(("VISp", "MOs")):
            ax = axes[i, j]
            d = df[df.region == region].dropna(subset=[f"auc_{test}_raw"])
            raw, det = d[f"auc_{test}_raw"].to_numpy(), d[f"auc_{test}_detrended"].to_numpy()
            ax.axhline(0.5, color=MUTED, lw=1, ls="--", zorder=0)
            for a, b in zip(raw, det):
                ax.plot([0, 1], [a, b], color="#cccccc", lw=1, zorder=1)
            ax.scatter(np.zeros_like(raw), raw, s=40, color=RAW, marker="o", edgecolor="white", lw=1.5, zorder=2)
            ax.scatter(np.ones_like(det), det, s=40, color=DETRENDED, marker="s", edgecolor="white", lw=1.5, zorder=2)
            for x, v, c in ((0, raw, RAW), (1, det, DETRENDED)):
                ax.plot([x - 0.15, x + 0.15], [v.mean()] * 2, color=c, lw=2.5)
                ax.text(x + 0.2, v.mean(), f"{v.mean():.2f}", va="center", color=INK, fontsize=9)
            ax.set_xticks([0, 1], ["raw", "drift removed"])
            ax.set_xlim(-0.4, 1.5)
            ax.set_title(f"{region}: {label} (n = {len(d)} sessions)")
            if j == 0:
                ax.set_ylabel("AUC of pre-stimulus PC1 score")
    fig.text(0.5, -0.01, "Dashed line: AUC = 0.5 (no prediction). Bars: mean across sessions.",
             ha="center", color=MUTED, fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "engagement_auc.png"))
    plt.close(fig)


def pairs_figure():
    """Per-mouse correlation (drift removed) for every pair that passed the filters."""
    sessions = pd.read_csv(os.path.join(RESULTS_DIR, "region_pairs_sessions.csv"))
    per_mouse = sessions.groupby(["A", "B", "mouse"]).r_detrended.agg(fisher_mean).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(9, 6.5), sharex=True)
    for ax, (name, title) in zip(axes, (("", "Distant pairs (≥ 2 mm)"), ("_close", "Nearby pairs (< 2 mm)"))):
        summ = pd.read_csv(os.path.join(RESULTS_DIR, f"region_pairs_summary{name}.csv"))
        summ = summ.sort_values("mean_r_detrended")
        ax.axvline(0, color=MUTED, lw=1, ls="--", zorder=0)
        for y, (_, p) in enumerate(summ.iterrows()):
            r = per_mouse[(per_mouse.A == p.A) & (per_mouse.B == p.B)].r_detrended.to_numpy()
            ax.plot([r.min(), r.max()], [y, y], color="#cccccc", lw=1, zorder=1)
            ax.scatter(r, np.full_like(r, y), s=16, color=RAW, alpha=0.7, edgecolor="none", zorder=2)
            ax.scatter(p.mean_r_detrended, y, s=60, marker="D", color=DETRENDED, edgecolor="white", lw=1.5, zorder=3)
        ax.set_yticks(range(len(summ)), [f"{a}–{b}" for a, b in zip(summ.A, summ.B)], fontsize=8)
        ax.set_title(title)
        ax.set_xlabel("Pearson r between PC1 scores (drift removed)")
    axes[0].scatter([], [], s=16, color=RAW, label="one mouse")
    axes[0].scatter([], [], s=60, marker="D", color=DETRENDED, label="mean across mice")
    axes[0].legend(loc="upper left", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, "region_pairs.png"))
    plt.close(fig)


def drift_figure():
    """Raw vs. drift-removed correlation for every region pair in every session."""
    d = pd.read_csv(os.path.join(RESULTS_DIR, "region_pairs_sessions.csv"))
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(d.r_raw, d.r_detrended, s=10, color=RAW, alpha=0.4, edgecolor="none")
    lim = [-1, 1]
    ax.plot(lim, lim, color=MUTED, lw=1, ls="--")
    ax.set_xlim(lim), ax.set_ylim(lim), ax.set_aspect("equal")
    ax.set_xlabel("r, raw PC1 scores")
    ax.set_ylabel("r, drift removed")
    ax.set_title(f"Slow drift inflates correlations\n({len(d)} region pairs × sessions)")
    ax.text(0.97, 0.03, f"median |r|: raw {d.r_raw.abs().median():.2f}, "
                        f"drift removed {d.r_detrended.abs().median():.2f}",
            transform=ax.transAxes, ha="right", fontsize=8, color=INK)
    fig.savefig(os.path.join(FIG_DIR, "drift_effect.png"))
    plt.close(fig)


if __name__ == "__main__":
    os.makedirs(FIG_DIR, exist_ok=True)
    auc_figure()
    pairs_figure()
    drift_figure()
