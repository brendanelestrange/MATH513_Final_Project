# MATH513 Project
## By Brendan LeStrange

PCA on the scikit-learn handwritten digits dataset (`load_digits`): 1,797 images of the digits 0–9, each 8×8 pixels (64 features). PCA is implemented from the SVD of the centered data matrix and checked against `sklearn.decomposition.PCA`.

## Repository layout

| Path | What it is |
|---|---|
| `pca_digits.py` | The whole analysis: SVD-based PCA, figures and result tables |
| `figures/` | Output figures (PNG) |
| `results/` | Output tables (CSV) and `summary.txt` with the numbers quoted in the paper |
| `paper/` | LaTeX source of the write-up (`main.tex`, `references.bib`) |

## How to run

```bash
python -m venv venv && source venv/bin/activate
pip install numpy matplotlib scikit-learn
python pca_digits.py
```

The run takes a few seconds and needs no downloads.

## Results

| | |
|---|---|
| Variance explained by PC1 / PC2 | 14.9% / 13.6% |
| Components for 90% / 95% / 99% of variance | 21 / 29 / 41 |
| Test accuracy, logistic regression on m PC scores | m=2: 58.9%, m=5: 85.3%, m=10: 94.7%, m=20: 96.2% |
| Test accuracy on all 64 pixels | 96.4% |

Accuracy uses a stratified 1,347 / 450 train/test split (seed 0), with PCA fit on the training set only.

![Explained variance](figures/explained_variance.png)
![PC1 vs PC2](figures/pc_scatter.png)
![Eigendigits](figures/eigendigits.png)
![Reconstructions](figures/reconstructions.png)
![Accuracy and reconstruction error vs k](figures/accuracy_vs_k.png)

The earlier Steinmetz et al. (2019) neural-data analysis is in the git history (up to commit `3397eaa`).
