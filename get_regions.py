"""Load Steinmetz et al. (2019) sessions from allData/: neurons by brain region, and trials."""
import os

import numpy as np
import pandas as pd

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "allData")
REGIONS = ("VISp", "MOs")


def _load(session, name):
    return np.load(os.path.join(DATA_DIR, session, f"{name}.npy")).ravel()


def list_sessions():
    return sorted(s for s in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, s)))


def _peak_channels(session):
    """Row of channels.brainLocation.tsv for every cluster's peak channel."""
    loc = pd.read_csv(os.path.join(DATA_DIR, session, "channels.brainLocation.tsv"), sep="\t")
    peak = _load(session, "clusters.peakChannel").astype(int) - 1  # peakChannel is 1-based
    return loc.iloc[peak].reset_index(drop=True)


def cluster_regions(session):
    """Allen region label of every cluster."""
    return _peak_channels(session)["allen_ontology"].to_numpy()


def cluster_positions(session):
    """CCF position (ap, dv, lr) in µm of every cluster."""
    return _peak_channels(session)[["ccf_ap", "ccf_dv", "ccf_lr"]].to_numpy()


def good_clusters(session):
    """True for the dataset's "good" units (phy annotation >= 2)."""
    return _load(session, "clusters._phy_annotation") >= 2


def load_region_spikes(session, regions=REGIONS, good_only=True):
    """Return {region: {"cluster_ids": array, "spike_times": list of sorted arrays, one per neuron}}."""
    labels = cluster_regions(session)
    keep = good_clusters(session) if good_only else np.ones(len(labels), bool)

    spk_t = _load(session, "spikes.times")
    spk_c = _load(session, "spikes.clusters").astype(int)
    order = np.argsort(spk_c, kind="stable")  # group by cluster, keep time order
    spk_t, spk_c = spk_t[order], spk_c[order]
    bounds = np.searchsorted(spk_c, np.arange(len(labels) + 1))

    out = {}
    for r in regions:
        ids = np.where((labels == r) & keep)[0]
        out[r] = {"cluster_ids": ids, "spike_times": [spk_t[bounds[i]:bounds[i + 1]] for i in ids]}
    return out


def load_trials(session):
    """One row per included trial, in time order."""
    def trial(name):
        return _load(session, f"trials.{name}")

    inc = trial("included").astype(bool)
    contrast = trial("visualStim_contrastLeft") + trial("visualStim_contrastRight")
    return pd.DataFrame({
        "stim_time": trial("visualStim_times")[inc],
        "choice": trial("response_choice")[inc],  # -1 or +1: turned the wheel, 0: no response
        "correct": trial("feedbackType")[inc] == 1,
        "stim_present": contrast[inc] > 0,
    })


def summary(regions=REGIONS):
    """Good-neuron count per region for every session."""
    rows = []
    for s in list_sessions():
        labels, good = cluster_regions(s), good_clusters(s)
        rows.append({"session": s, **{r: int(((labels == r) & good).sum()) for r in regions}})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = summary()
    df.to_csv(os.path.join(os.path.dirname(DATA_DIR), "region_summary.csv"), index=False)
    print(df.to_string(index=False))
    both = df[(df[list(REGIONS)] > 0).all(axis=1)]
    print(f"\n{len(both)} sessions have both {' and '.join(REGIONS)}:")
    print(both.to_string(index=False))
