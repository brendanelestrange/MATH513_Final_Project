"""
MATH 513 final project: does pre-stimulus population activity in mouse primary
visual cortex (VISp) and secondary motor cortex (MOs) predict whether the mouse
engages with the upcoming trial?

Data: Steinmetz et al. (2019). For each session and region:
  1. Count each neuron's spikes in a pre-stimulus window: an n_trials x n_neurons matrix.
  2. Optionally remove each neuron's slow drift across the session.
  3. Center, run PCA, and project each trial onto PC1: one score z per trial.
  4. Compare z between engaged and missed trials, and correct and wrong trials, with an AUC.
"""
import os

import numpy as np
import pandas as pd

from get_regions import load_region_spikes, load_trials

# Sessions with neurons in both VISp and MOs (good units; counts from region_summary.csv)
#   session                VISp  MOs
#   Cori_2016-12-14         178  113
#   Forssmann_2017-11-01     39   92
#   Hench_2017-06-15         48  113
#   Lederberg_2017-12-05     66    6   <- very few MOs
#   Lederberg_2017-12-07     42  186
#   Muller_2017-01-07       133   65
#   Radnitz_2017-01-08       94   80
#   Radnitz_2017-01-09      162  166
#   Theiler_2017-10-11       15   54   <- very few VISp
SESSIONS = [
    "Cori_2016-12-14",
    "Forssmann_2017-11-01",
    "Hench_2017-06-15",
    "Lederberg_2017-12-05",
    "Lederberg_2017-12-07",
    "Muller_2017-01-07",
    "Radnitz_2017-01-08",
    "Radnitz_2017-01-09",
    "Theiler_2017-10-11",
]
REGIONS = ("VISp", "MOs")
WINDOW = (-0.5, 0.0)  # seconds relative to stimulus onset
DRIFT_WIN = 31        # trials (about 2 min) in the moving average treated as drift
MIN_TRIALS = 10       # fewest trials per group for an AUC
HERE = os.path.dirname(os.path.abspath(__file__))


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
    """Center X, take PC1 of its covariance matrix, and project every row onto it.

    PC1's sign is arbitrary, so it is flipped to make its loadings sum to >= 0:
    z > 0 then means more population firing than average.
    """
    Xc = X - X.mean(axis=0)
    _, evecs = np.linalg.eigh(Xc.T @ Xc / (len(Xc) - 1))  # eigenvalues in ascending order
    w1 = evecs[:, -1]
    return Xc @ (w1 if w1.sum() >= 0 else -w1)


def auc(pos, neg):
    """P(a random value from pos > a random value from neg); ties count half."""
    diff = pos[:, None] - neg[None, :]
    return (diff > 0).mean() + 0.5 * (diff == 0).mean()


def session_scores(session):
    """The session's trials, and per region its neuron count and raw/detrended PC1 scores."""
    trials = load_trials(session)
    spikes = load_region_spikes(session, regions=REGIONS)
    scores = {}
    for r in REGIONS:
        X = spike_count_matrix(spikes[r]["spike_times"], trials.stim_time.to_numpy())
        scores[r] = {"neurons": X.shape[1], "raw": pc1_scores(X), "detrended": pc1_scores(remove_drift(X))}
    return trials, scores


def engagement_analysis():
    """AUC of PC1 scores for engaged vs. missed and correct vs. wrong trials."""
    rows = []
    for s in SESSIONS:
        trials, scores = session_scores(s)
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
            row = {"session": s, "region": r, "neurons": scores[r]["neurons"]}
            row.update({f"n_{g}": int(m.sum()) for g, m in groups.items()})
            for a, b in (("engaged", "miss"), ("correct", "wrong")):
                enough = min(groups[a].sum(), groups[b].sum()) >= MIN_TRIALS
                for version in ("raw", "detrended"):
                    z = scores[r][version]
                    row[f"auc_{a}_{version}"] = auc(z[groups[a]], z[groups[b]]) if enough else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def cross_region_analysis():
    """Earlier result: Pearson r between VISp and MOs PC1 scores across trials."""
    rows = []
    for s in SESSIONS:
        _, scores = session_scores(s)
        rows.append({"session": s, **{
            f"r_{v}": np.corrcoef(scores["VISp"][v], scores["MOs"][v])[0, 1] for v in ("raw", "detrended")}})
    # TODO (null test): what r would you expect if the trial pairing between VISp
    # and MOs meant nothing? Compare each session's r against that.
    return pd.DataFrame(rows)


if __name__ == "__main__":
    results = engagement_analysis()
    results.to_csv(os.path.join(HERE, "engagement_results.csv"), index=False)
    pd.set_option("display.width", 200)
    print(f"Does pre-stimulus PC1 predict engagement?  window = {WINDOW} s, trials with a stimulus only")
    print("AUC = P(z on an engaged trial > z on a missed trial); 0.5 = no prediction\n")
    print(results.round(2).to_string(index=False))
