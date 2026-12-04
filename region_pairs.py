"""Search every session for pairs of brain regions whose pre-stimulus PC1 scores
are correlated across trials, consistently across mice.

    python region_pairs.py          distant pairs (centroids >= MIN_DIST_UM apart)
    python region_pairs.py close    nearby pairs  (centroids <  MIN_DIST_UM apart)

Writes results/region_pairs_sessions.csv and results/region_pairs_summary[_close].csv.

Per-session PC1 scores are cached in ~/region_pairs_cache, so only the first run is slow.
"""
import os
import sys

import numpy as np
import pandas as pd

from final_project import pc1_scores, remove_drift, spike_count_matrix
from get_regions import (RESULTS_DIR, cluster_positions, cluster_regions, good_clusters, list_sessions,
                         load_region_spikes, load_trials)

MIN_NEURONS = 10   # per region per session
MIN_MICE = 5       # a pair must be recorded together in at least this many mice
MIN_DIST_UM = 2000
CACHE = os.path.join(os.path.expanduser("~"), "region_pairs_cache")


def is_gray_matter(label):
    """False for unassigned channels ('root', 'void') and fiber tracts (lowercase Allen acronyms)."""
    return isinstance(label, str) and label not in ("root", "void") and label[:1].isupper()


def session_scores(session):
    """{region: {"raw", "detrended", "position", "n"}} for every region with enough good units."""
    path = os.path.join(CACHE, f"{session}.npz")
    if not os.path.exists(path):
        labels, good, xyz = cluster_regions(session), good_clusters(session), cluster_positions(session)
        regions = [r for r in np.unique(labels)
                   if is_gray_matter(r) and ((labels == r) & good).sum() >= MIN_NEURONS]
        spikes = load_region_spikes(session, regions=regions)
        stim = load_trials(session).stim_time.to_numpy()
        data = {}
        for r in regions:
            X = spike_count_matrix(spikes[r]["spike_times"], stim)
            ids = spikes[r]["cluster_ids"]
            data.update({f"{r}|raw": pc1_scores(X), f"{r}|detrended": pc1_scores(remove_drift(X)),
                         f"{r}|position": xyz[ids].mean(axis=0), f"{r}|n": len(ids)})
        os.makedirs(CACHE, exist_ok=True)
        np.savez(path, **data)

    scores = {}
    with np.load(path) as f:
        for key in f.files:
            region, field = key.split("|")
            scores.setdefault(region, {})[field] = f[key]
    return scores


def fisher_mean(r):
    """Average of correlations, taken on the Fisher z scale."""
    return np.tanh(np.arctanh(np.clip(r, -0.999, 0.999)).mean())


def pair_correlations():
    """One row per (session, region pair) with r, plus each region's centroid across sessions."""
    rows, positions = [], {}
    for s in list_sessions():
        scores = session_scores(s)
        for region, d in scores.items():
            positions.setdefault(region, []).append((d["position"], d["n"]))
        regions = sorted(scores)
        for i, a in enumerate(regions):
            for b in regions[i + 1:]:
                rows.append({"session": s, "mouse": s.split("_")[0], "A": a, "B": b, **{
                    f"r_{v}": np.corrcoef(scores[a][v], scores[b][v])[0, 1] for v in ("raw", "detrended")}})
    centroid = {r: sum(p * n for p, n in v) / sum(n for _, n in v) for r, v in positions.items()}
    return pd.DataFrame(rows), centroid


def summarize(pairs, centroid, close=False):
    """Per pair: average r within each mouse, then across mice."""
    per_mouse = pairs.groupby(["A", "B", "mouse"])[["r_raw", "r_detrended"]].agg(fisher_mean).reset_index()
    rows = []
    for (a, b), g in per_mouse.groupby(["A", "B"]):
        dist = np.linalg.norm(centroid[a] - centroid[b])
        if len(g) < MIN_MICE or (dist < MIN_DIST_UM) != close:
            continue
        sign = np.sign(g.r_detrended.mean())  # direction most mice agree on
        rows.append({
            "A": a, "B": b, "dist_mm": dist / 1000, "n_mice": len(g),
            "mean_r_raw": fisher_mean(g.r_raw),
            "mean_r_detrended": fisher_mean(g.r_detrended),
            "worst_mouse_r_detrended": (sign * g.r_detrended).min(),  # < 0: some mouse goes the other way
            "mice_same_sign": int((np.sign(g.r_detrended) == sign).sum()),
        })
    return pd.DataFrame(rows).sort_values("worst_mouse_r_detrended", ascending=False)


if __name__ == "__main__":
    close = sys.argv[1:] == ["close"]
    pairs, centroid = pair_correlations()
    table = summarize(pairs, centroid, close)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    pairs.to_csv(os.path.join(RESULTS_DIR, "region_pairs_sessions.csv"), index=False)
    table.to_csv(os.path.join(RESULTS_DIR, f"region_pairs_summary{'_close' if close else ''}.csv"), index=False)
    print(table.round(3).to_string(index=False))
