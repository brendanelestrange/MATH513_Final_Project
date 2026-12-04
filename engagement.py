"""Does pre-stimulus PC1 predict engagement?

For each session in final_project.SESSIONS and each region (VISp, MOs):
  1. Pre-stimulus spike counts and PC1 trial scores z (same window as final_project.py).
     PC1's sign is fixed so its loadings sum to >= 0, so z > 0 means
     "more population firing than average" in every session.
  2. Label trials. Only trials WITH a stimulus are used, because on blank-screen
     trials holding still is the correct answer, not disengagement.
       engaged = mouse turned the wheel      (response_choice != 0)
       miss    = mouse did not respond       (response_choice == 0)
     Second label, on the same trials: correct vs incorrect (feedbackType).
  3. Compare z between the two groups with the AUC: the probability that a
     randomly chosen engaged trial has a higher z than a randomly chosen miss trial.
     0.5 = z tells you nothing; above 0.5 = higher z on engaged trials;
     below 0.5 = lower z on engaged trials.
Done twice: raw z, and z after removing each neuron's slow drift before PCA.
"""
import os
import numpy as np
import pandas as pd

from get_regions import load_region_spikes, DATA_DIR
from final_project import SESSIONS, WINDOW, spike_count_matrix
from region_pairs import moving_average, DRIFT_WIN

REGIONS = ("VISp", "MOs")
MIN_TRIALS = 10  # per group


def load_trials(session):
    """Stimulus times and labels for included trials, in the same order."""
    d = os.path.join(DATA_DIR, session)
    L = lambda f: np.load(os.path.join(d, f"trials.{f}.npy")).ravel()
    inc = L("included").astype(bool)
    return pd.DataFrame({
        "stim": L("visualStim_times")[inc],
        "choice": L("response_choice")[inc],
        "correct": L("feedbackType")[inc] == 1,
        "stim_present": (L("visualStim_contrastLeft")[inc] + L("visualStim_contrastRight")[inc]) > 0,
    })


def pc1_scores_signed(X):
    Xc = X - X.mean(axis=0)
    evals, evecs = np.linalg.eigh(Xc.T @ Xc / (len(Xc) - 1))
    w = evecs[:, -1]
    if w.sum() < 0:
        w = -w
    return Xc @ w


def auc(pos, neg):
    """P(random pos > random neg), ties count half (Mann-Whitney U / n1 n2)."""
    allv = np.concatenate([pos, neg])
    order = allv.argsort()
    ranks = np.empty(len(allv))
    ranks[order] = np.arange(1, len(allv) + 1)
    for v in np.unique(allv):  # average ranks for ties
        m = allv == v
        ranks[m] = ranks[m].mean()
    U = ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2
    return U / (len(pos) * len(neg))


def run():
    """Run the analysis, save engagement_results.csv, return the table."""
    rows = []
    for s in SESSIONS:
        tr = load_trials(s)
        regions = load_region_spikes(s, regions=REGIONS, good_only=True)
        for r in REGIONS:
            X = spike_count_matrix(regions[r]["spike_times"], tr.stim.to_numpy())
            z = {"raw": pc1_scores_signed(X),
                 "det": pc1_scores_signed(X - moving_average(X, DRIFT_WIN))}
            stim = tr.stim_present.to_numpy()
            engaged = stim & (tr.choice != 0).to_numpy()
            miss = stim & (tr.choice == 0).to_numpy()
            corr = stim & engaged & tr.correct.to_numpy()
            wrong = stim & engaged & ~tr.correct.to_numpy()
            row = {"session": s, "region": r, "neurons": X.shape[1],
                   "n_engaged": engaged.sum(), "n_miss": miss.sum(),
                   "n_correct": corr.sum(), "n_wrong": wrong.sum()}
            for k, zz in z.items():
                ok1 = min(engaged.sum(), miss.sum()) >= MIN_TRIALS
                ok2 = min(corr.sum(), wrong.sum()) >= MIN_TRIALS
                row[f"auc_engaged_{k}"] = auc(zz[engaged], zz[miss]) if ok1 else np.nan
                row[f"auc_correct_{k}"] = auc(zz[corr], zz[wrong]) if ok2 else np.nan
            rows.append(row)

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(os.path.dirname(os.path.abspath(__file__)), "engagement_results.csv"), index=False)
    return df


def report(df):
    pd.set_option("display.width", 200)
    print(f"Does pre-stimulus PC1 predict engagement?  window = {WINDOW} s, trials with a stimulus only")
    print("AUC = P(engaged trial has higher z than miss trial); 0.5 = no prediction\n")
    print(df.round(2).to_string(index=False))


if __name__ == "__main__":
    report(run())
