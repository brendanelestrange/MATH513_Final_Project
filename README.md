# MATH513 Project
## By Brendan LeStrange

The idea behind this project is to use PCA to ask whether a brain region's activity *before* a trial starts tells us anything about how the mouse will behave on that trial.

We use the Neuropixels recordings from Steinmetz et al. (2019). For each session and brain region:

1. Count each neuron's spikes in the 0.5 s before the visual stimulus, giving an `n_trials × n_neurons` matrix.
2. Optionally remove each neuron's slow drift across the session (a 31-trial moving average, about 2 minutes).
3. Center the matrix, run PCA, and project every trial onto PC1, giving one score per trial. PC1's sign is fixed so a positive score means above-average population firing.
4. Use that score to (a) separate trial outcomes, measured with an AUC, and (b) correlate regions with each other across trials.

## Repository layout

| Path | What it is |
|---|---|
| `get_regions.py` | Loads sessions from `allData/`: neurons by brain region, spike times, and trials |
| `final_project.py` | PCA pipeline and the engagement / correctness AUC analysis for VISp and MOs |
| `region_pairs.py` | Searches all sessions for region pairs whose PC1 scores correlate consistently across mice |
| `make_figures.py` | Builds every figure in `figures/` from the CSVs in `results/` |
| `results/` | Output tables (CSV) |
| `figures/` | Output figures (PNG) |

## How to run

Requires Python 3 with `numpy`, `pandas` and `matplotlib`:

```bash
python -m venv venv && source venv/bin/activate
pip install numpy pandas matplotlib
```

Put the Steinmetz et al. (2019) session folders (e.g. `allData/Cori_2016-12-14/`) in `allData/`, which is not tracked by git. Then:

```bash
python get_regions.py          # results/region_summary.csv: good neurons per region per session
python final_project.py        # results/engagement_results.csv
python region_pairs.py         # results/region_pairs_sessions.csv, region_pairs_summary.csv (pairs >= 2 mm apart)
python region_pairs.py close   # results/region_pairs_summary_close.csv (pairs < 2 mm apart)
python make_figures.py         # figures/*.png (needs only results/, not allData/)
```

`region_pairs.py` caches per-session PC1 scores in `~/region_pairs_cache`, so only its first run is slow.

## Results

### 1. Pre-stimulus PC1 does not reliably predict engagement or correctness

![AUC per session](figures/engagement_auc.png)

We used the 9 sessions that recorded both VISp and MOs, keeping only trials with a stimulus (on blank trials, not moving is the correct response). AUC is the probability that a randomly chosen engaged (or correct) trial has a higher PC1 score than a randomly chosen missed (or wrong) trial; 0.5 means no prediction. Sessions with fewer than 10 trials in either group were skipped.

- **Engaged vs. missed (6 sessions):** in MOs the raw score looked predictive, with a mean AUC of 0.44 and 5 of 6 sessions below 0.5. After removing slow drift, the mean moved to 0.52 and the sessions split 3 and 3. VISp stayed near chance either way (0.49 raw, 0.52 drift removed).
- **Correct vs. wrong (8 sessions):** near chance in both regions (VISp 0.52 → 0.50, MOs 0.49 → 0.47).

So most of the apparent MOs effect tracks slow changes over the session rather than trial-by-trial state. If misses are not spread evenly through a session, anything that drifts over the session can look like it "predicts" them.

### 2. No pair of regions is correlated consistently across mice

![Per-mouse correlations for each region pair](figures/region_pairs.png)

Across all 39 sessions we took every pair of gray-matter regions with at least 10 good neurons each, correlated their PC1 scores across trials, averaged within each mouse (Fisher z), and kept pairs recorded together in at least 5 mice.

- None of the 19 distant pairs or 13 nearby pairs had the same sign of correlation in every mouse.
- After removing drift, the largest mean correlation across mice was 0.11 for distant pairs and 0.16 for nearby pairs.

### 3. Slow drift inflates correlations

![Raw vs. drift-removed correlation](figures/drift_effect.png)

Across all 1,256 region-pair × session correlations, the median |r| fell from 0.17 to 0.11 once drift was removed, and many strong raw correlations disappeared or flipped sign. Shared slow drift is a confound that has to be removed before reading PC1 correlations as functional coupling.

## Reference

Steinmetz, N. A., Zatka-Haas, P., Carandini, M., & Harris, K. D. (2019). Distributed coding of choice, action and engagement across the mouse brain. *Nature*, 576, 266–273.
