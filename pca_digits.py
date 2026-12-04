"""PCA on the scikit-learn handwritten digits dataset.

PCA is implemented directly from the SVD of the centered data matrix and
checked against sklearn.decomposition.PCA. The script then produces:

  figures/explained_variance.png  scree plot + cumulative explained variance (90% level marked)
  figures/pc_scatter.png          every image projected onto PC1 and PC2
  figures/eigendigits.png         the mean image and the first 10 components
  figures/reconstructions.png     test images rebuilt from k components
  figures/accuracy_vs_k.png       classifier accuracy and reconstruction error vs k
  results/variance.csv            per-component and cumulative explained variance
  results/accuracy_vs_k.csv       test accuracy and reconstruction MSE for each k
  results/summary.txt             headline numbers quoted in the paper

Run:  python pca_digits.py
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

SEED = 0
FIG = Path("figures")
RES = Path("results")
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False})


# ---------------------------------------------------------------------------
# PCA from the SVD
# ---------------------------------------------------------------------------
class SVDPCA:
    """PCA via the thin SVD of the centered data matrix X - mu = U S V^T.

    The rows of V^T are the principal directions, the eigenvalues of the sample
    covariance are S^2 / (n - 1), and the scores are (X - mu) V = U S.
    """

    def fit(self, X):
        self.mean_ = X.mean(axis=0)
        Xc = X - self.mean_
        U, S, Vt = np.linalg.svd(Xc, full_matrices=False)
        # Fix the sign of each component so the largest-|loading| entry is positive.
        signs = np.sign(Vt[np.arange(len(Vt)), np.abs(Vt).argmax(axis=1)])
        self.components_ = Vt * signs[:, None]
        self.explained_variance_ = S**2 / (X.shape[0] - 1)
        self.explained_variance_ratio_ = self.explained_variance_ / self.explained_variance_.sum()
        return self

    def transform(self, X, k=None):
        W = self.components_ if k is None else self.components_[:k]
        return (X - self.mean_) @ W.T

    def inverse_transform(self, Z):
        k = Z.shape[1]
        return Z @ self.components_[:k] + self.mean_


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------
digits = load_digits()
X, y = digits.data.astype(float), digits.target  # 1797 x 64, pixel values 0-16
n, d = X.shape

pca = SVDPCA().fit(X)

# Check against scikit-learn (components agree up to sign).
sk = PCA(n_components=d, svd_solver="full").fit(X)
assert np.allclose(pca.explained_variance_, sk.explained_variance_)
assert np.allclose(np.abs(pca.components_ @ sk.components_.T).diagonal()[:40], 1.0, atol=1e-6)
print("From-scratch SVD PCA matches sklearn.decomposition.PCA")

evr = pca.explained_variance_ratio_
cum = np.cumsum(evr)
k_for = {p: int(np.searchsorted(cum, p) + 1) for p in (0.5, 0.8, 0.9, 0.95, 0.99)}
n_zero_var = int((X.var(axis=0) == 0).sum())

np.savetxt(
    RES / "variance.csv",
    np.column_stack([np.arange(1, d + 1), evr, cum]),
    delimiter=",",
    header="component,explained_variance_ratio,cumulative",
    comments="",
    fmt=["%d", "%.6f", "%.6f"],
)

# ---------------------------------------------------------------------------
# Figure 1: explained variance
# ---------------------------------------------------------------------------
fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
ax[0].bar(np.arange(1, 31), 100 * evr[:30], color="#4C72B0")
ax[0].set(xlabel="Principal component", ylabel="Variance explained (%)", title="Scree plot (first 30)")
ax[1].plot(np.arange(1, d + 1), 100 * cum, color="#4C72B0", lw=2)
k90 = k_for[0.9]
ax[1].axhline(90, color="#DD8452", ls="--", lw=1)
ax[1].axvline(k90, color="#DD8452", ls="--", lw=1)
ax[1].annotate(f"90% at m={k90}", (k90 + 1.5, 62), color="#DD8452")
ax[1].set(xlabel="Number of components m", ylabel="Cumulative variance (%)",
          title="Cumulative explained variance", ylim=(0, 102))
fig.tight_layout()
fig.savefig(FIG / "explained_variance.png", dpi=200)
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 2: projection onto PC1 / PC2
# ---------------------------------------------------------------------------
Z = pca.transform(X, 2)
cmap = plt.get_cmap("tab10")
fig, ax = plt.subplots(figsize=(6.2, 5.2))
for digit in range(10):
    m = y == digit
    ax.scatter(Z[m, 0], Z[m, 1], s=8, alpha=0.6, color=cmap(digit), label=str(digit))
    cx, cy = np.median(Z[m], axis=0)
    ax.text(cx, cy, str(digit), fontsize=15, weight="bold", ha="center", va="center",
            color="black", bbox=dict(boxstyle="circle,pad=0.2", fc="white", ec=cmap(digit), lw=2))
ax.set(xlabel=f"PC1 ({100 * evr[0]:.1f}% of variance)", ylabel=f"PC2 ({100 * evr[1]:.1f}% of variance)",
       title="Digits projected onto the first two principal components")
ax.legend(title="Digit", markerscale=2, fontsize=8, ncol=2, frameon=False, loc="upper left",
          bbox_to_anchor=(1.0, 1.0))
fig.tight_layout()
fig.savefig(FIG / "pc_scatter.png", dpi=200)
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 3: mean image and eigendigits
# ---------------------------------------------------------------------------
fig, axes = plt.subplots(1, 11, figsize=(12, 1.6))
axes[0].imshow(pca.mean_.reshape(8, 8), cmap="gray_r")
axes[0].set_title("mean", fontsize=9)
for i in range(10):
    comp = pca.components_[i].reshape(8, 8)
    v = np.abs(comp).max()
    axes[i + 1].imshow(comp, cmap="RdBu_r", vmin=-v, vmax=v)
    axes[i + 1].set_title(f"PC{i + 1}\n{100 * evr[i]:.1f}%", fontsize=9)
for a in axes:
    a.set_xticks([])
    a.set_yticks([])
fig.tight_layout()
fig.savefig(FIG / "eigendigits.png", dpi=200)
plt.close(fig)

# ---------------------------------------------------------------------------
# Classification and reconstruction vs k (PCA fit on the training set only)
# ---------------------------------------------------------------------------
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, stratify=y, random_state=SEED)
pca_tr = SVDPCA().fit(X_tr)

ks = [1, 2, 3, 5, 10, 15, 20, 30, 40, 64]
rows = []
for k in ks:
    Z_tr, Z_te = pca_tr.transform(X_tr, k), pca_tr.transform(X_te, k)
    clf = LogisticRegression(max_iter=10000).fit(Z_tr, y_tr)
    acc = clf.score(Z_te, y_te)
    mse = np.mean((X_te - pca_tr.inverse_transform(Z_te)) ** 2)
    rows.append((k, acc, mse))
    print(f"k={k:2d}  test accuracy={acc:.3f}  reconstruction MSE={mse:.3f}")
rows = np.array(rows)
np.savetxt(RES / "accuracy_vs_k.csv", rows, delimiter=",", header="k,test_accuracy,reconstruction_mse",
           comments="", fmt=["%d", "%.4f", "%.4f"])

fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
ax[0].plot(rows[:, 0], 100 * rows[:, 1], "o-", color="#4C72B0", lw=2)
ax[0].axhline(100 * rows[-1, 1], color="gray", ls=":", lw=1)
ax[0].text(64, 100 * rows[-1, 1] - 6, "all 64 pixels", ha="right", color="gray", fontsize=9)
ax[0].set(xlabel="Number of components m", ylabel="Test accuracy (%)",
          title="Logistic regression on m PC scores", ylim=(0, 102))
ax[1].plot(rows[:, 0], rows[:, 2], "o-", color="#C44E52", lw=2)
ax[1].set(xlabel="Number of components m", ylabel="Mean squared error per pixel",
          title="Reconstruction error on test images")
fig.tight_layout()
fig.savefig(FIG / "accuracy_vs_k.png", dpi=200)
plt.close(fig)

# ---------------------------------------------------------------------------
# Figure 4: reconstructions of test images
# ---------------------------------------------------------------------------
recon_ks = [1, 2, 5, 10, 20, 64]
picks = [np.flatnonzero(y_te == dgt)[0] for dgt in (0, 2, 4, 7, 9)]
fig, axes = plt.subplots(len(picks), len(recon_ks) + 1, figsize=(7.5, 6.2))
for r, idx in enumerate(picks):
    x = X_te[idx : idx + 1]
    axes[r, 0].imshow(x.reshape(8, 8), cmap="gray_r", vmin=0, vmax=16)
    for c, k in enumerate(recon_ks):
        xr = pca_tr.inverse_transform(pca_tr.transform(x, k))
        axes[r, c + 1].imshow(xr.reshape(8, 8), cmap="gray_r", vmin=0, vmax=16)
for c, title in enumerate(["original"] + [f"m={k}" for k in recon_ks]):
    axes[0, c].set_title(title, fontsize=10)
for a in axes.ravel():
    a.set_xticks([])
    a.set_yticks([])
fig.tight_layout()
fig.savefig(FIG / "reconstructions.png", dpi=200)
plt.close(fig)

# ---------------------------------------------------------------------------
# Summary numbers
# ---------------------------------------------------------------------------
acc = dict(zip(rows[:, 0].astype(int), rows[:, 1]))
mse = dict(zip(rows[:, 0].astype(int), rows[:, 2]))
lines = [
    f"samples={n} features={d} classes=10 zero_variance_pixels={n_zero_var}",
    f"train={len(y_tr)} test={len(y_te)} seed={SEED}",
    f"PC1={100 * evr[0]:.2f}% PC2={100 * evr[1]:.2f}% PC1+PC2={100 * cum[1]:.2f}%",
    f"top10_cumulative={100 * cum[9]:.2f}%",
    "components needed: " + ", ".join(f"{int(100 * p)}%->{k}" for p, k in k_for.items()),
    "test accuracy: " + ", ".join(f"k={k}:{100 * a:.1f}%" for k, a in acc.items()),
    "reconstruction MSE: " + ", ".join(f"k={k}:{m:.3f}" for k, m in mse.items()),
    f"mean per-pixel variance of test set={X_te.var(axis=0).mean():.3f}",
]
(RES / "summary.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
