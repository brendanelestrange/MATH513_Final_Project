"""Does pre-stimulus population activity in VISp and MOs predict whether the mouse
engages with the upcoming trial? (Steinmetz et al., 2019)

For each session and region:
  1. Count each neuron's spikes in a pre-stimulus window -> n_trials x n_neurons matrix.
  2. Optionally remove each neuron's slow drift across the session.
  3. Center, run PCA, and project each trial onto PC1 -> one score z per trial.
  4. AUC of z for engaged vs. missed and correct vs. wrong trials.

    python final_project.py   -> results/engagement_results.csv
"""
import os

import numpy as np
import pandas as pd

from get_regions import RESULTS_DIR, load_region_spikes, load_trials

# Sessions with good units in both VISp and MOs (see results/region_summary.csv)
SESSIONS = [
    "Cori_2016-12-14", "Forssmann_2017-11-01", "Hench_2017-06-15",
    "Lederberg_2017-12-05", "Lederberg_2017-12-07", "Muller_2017-01-07",
    "Radnitz_2017-01-08", "Radnitz_2017-01-09", "Theiler_2017-10-11",
]
REGIONS = ("VISp", "MOs")
WINDOW = (-0.5, 0.0)  # seconds relative to stimulus onset
DRIFT_WIN = 31        # trials (about 2 min) in the moving average treated as drift
MIN_TRIALS = 10       # fewest trials per group for an AUC


def spike_count_matrix(spike_times, event_times, window=WINDOW):
    """X[i, j] = spikes of neuron j in [event_i + window[0], event_i + window[1])."""
    lo, hi = event_times + window[0], event_times + window[1]
    return np.column_stack([np.searchsorted(t, hi) - np.searchsorted(t, lo) for t in spike_times]).astype(float)


def remove_drift(X, w=DRIFT_WIN):
    """Subtract each column's centered moving average over w rows (shorter at the edges)."""
    c = np.vstack([np.zeros((1, X.shape[1])), np.cumsum(X, axis=0)])
    i = np.arange(len(X))
    lo, hi = np.maximum(i - w // 2, 0), np.minimum(i + w // 2 + 1, len(X))
    return X - (c[hi] - c[lo]) / (hi - lo)[:, None]


def pc1_scores(X):
    """Project the centered rows of X onto PC1, signed so z > 0 means above-average firing."""
    Xc = X - X.mean(axis=0)
    _, evecs = np.linalg.eigh(Xc.T @ Xc / (len(Xc) - 1))  # eigenvalues ascending
    w1 = evecs[:, -1]
    return Xc @ (w1 if w1.sum() >= 0 else -w1)


def auc(pos, neg):
    """P(random value from pos > random value from neg); ties count half."""
    diff = pos[:, None] - neg[None, :]
    return (diff > 0).mean() + 0.5 * (diff == 0).mean()


def engagement_analysis():
    rows = []
    for s in SESSIONS:
        trials = load_trials(s)
        spikes = load_region_spikes(s, regions=REGIONS)
        # Blank-screen trials are left out: holding still is the correct answer there.
        stim = trials.stim_present.to_numpy()
        responded = trials.choice.to_numpy() != 0
        correct = trials.correct.to_numpy()
        groups = {
            "engaged": stim & responded,
            "miss": stim & ~responded,
            "correct": stim & responded & correct,
            "wrong": stim & responded & ~correct,
        }
        for r in REGIONS:
            X = spike_count_matrix(spikes[r]["spike_times"], trials.stim_time.to_numpy())
            z = {"raw": pc1_scores(X), "detrended": pc1_scores(remove_drift(X))}
            row = {"session": s, "region": r, "neurons": X.shape[1]}
            row.update({f"n_{g}": int(m.sum()) for g, m in groups.items()})
            for a, b in (("engaged", "miss"), ("correct", "wrong")):
                enough = min(groups[a].sum(), groups[b].sum()) >= MIN_TRIALS
                for v in z:
                    row[f"auc_{a}_{v}"] = auc(z[v][groups[a]], z[v][groups[b]]) if enough else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    results = engagement_analysis()
    os.makedirs(RESULTS_DIR, exist_ok=True)
    results.to_csv(os.path.join(RESULTS_DIR, "engagement_results.csv"), index=False)
    print(results.round(2).to_string(index=False))
