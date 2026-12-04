"""
DAV Final Lab — Part 3
Synthetic-vs-real quality evaluation.
Outputs:  figures/quality/*.png
"""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from scipy.spatial.distance import jensenshannon

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FIG  = ROOT / "figures" / "quality"
FIG.mkdir(parents=True, exist_ok=True)

real = pd.read_csv(DATA / "spotify_cleaned.csv")
syn  = pd.read_csv(DATA / "spotify_synthetic.csv")

num_cols = ["track_popularity","danceability","energy","loudness","speechiness",
            "acousticness","instrumentalness","liveness","valence","tempo",
            "duration_ms"]

# ----------------------------------------------------------------------------
# 1. Descriptive statistics table
# ----------------------------------------------------------------------------
def describe(df, label):
    d = df[num_cols].agg(["mean","median","std","var","min","max",
                          lambda x: x.quantile(.25),
                          lambda x: x.quantile(.75)]).T
    d.columns = ["mean","median","std","variance","min","max","Q1","Q3"]
    d["dataset"] = label
    return d

desc_real = describe(real, "Real")
desc_syn  = describe(syn,  "Synthetic")
desc_cmp  = desc_real.join(desc_syn, lsuffix="_real", rsuffix="_syn", how="outer")
desc_cmp.to_csv(FIG / "descriptive_stats.csv")

# heatmap-style table image
fig, ax = plt.subplots(figsize=(12, 7))
ax.axis("off")
tbl = ax.table(cellText=np.round(desc_cmp.drop(columns=["dataset_real","dataset_syn"])
                                          .astype(float).values, 3),
               rowLabels=desc_cmp.index,
               colLabels=desc_cmp.drop(columns=["dataset_real","dataset_syn"]).columns,
               loc="center", cellLoc="center")
tbl.auto_set_font_size(False); tbl.set_fontsize(8); tbl.scale(1, 1.4)
plt.title("Descriptive statistics — Real vs Synthetic")
plt.savefig(FIG / "descriptive_stats_table.png", dpi=150, bbox_inches="tight")
plt.close()

# ----------------------------------------------------------------------------
# 2. Distribution plots (hist + KDE overlay)
# ----------------------------------------------------------------------------
for c in num_cols:
    fig, ax = plt.subplots(figsize=(7, 4))
    sns.histplot(real[c], kde=True, color="tab:blue",  label="Real",
                 stat="density", alpha=0.4, ax=ax, bins=40)
    sns.histplot(syn[c],  kde=True, color="tab:orange",label="Synthetic",
                 stat="density", alpha=0.4, ax=ax, bins=40)
    ax.set_title(f"{c} — Real vs Synthetic")
    ax.legend()
    plt.tight_layout()
    plt.savefig(FIG / f"dist_{c}.png", dpi=150, bbox_inches="tight")
    plt.close()

# violin comparison
fig, axes = plt.subplots(3, 4, figsize=(18, 10))
for ax, c in zip(axes.flat, num_cols):
    long = pd.concat([pd.DataFrame({"value": real[c], "src": "Real"}),
                      pd.DataFrame({"value": syn[c],  "src": "Synthetic"})])
    sns.violinplot(data=long, x="src", y="value", ax=ax, inner="quart")
    ax.set_title(c, fontsize=9); ax.set_xlabel("")
plt.suptitle("Violin comparison — Real vs Synthetic")
plt.tight_layout()
plt.savefig(FIG / "violin_all.png", dpi=150, bbox_inches="tight")
plt.close()

# ----------------------------------------------------------------------------
# 3. Categorical distributions
# ----------------------------------------------------------------------------
for c in ["playlist_genre", "playlist_subgenre", "mode"]:
    r = real[c].value_counts(normalize=True).rename("Real")
    s = syn[c].value_counts(normalize=True).rename("Synthetic")
    cmp = pd.concat([r, s], axis=1).fillna(0)
    cmp.plot(kind="bar", figsize=(10, 4), color=["tab:blue","tab:orange"])
    plt.title(f"{c} — proportion comparison"); plt.ylabel("proportion")
    plt.tight_layout()
    plt.savefig(FIG / f"cat_{c}.png", dpi=150, bbox_inches="tight")
    plt.close()

# ----------------------------------------------------------------------------
# 4. Correlation heatmaps
# ----------------------------------------------------------------------------
corr_real = real[num_cols].corr()
corr_syn  = syn[num_cols].corr()
diff      = (corr_real - corr_syn).abs()

for mat, name in [(corr_real, "corr_real"), (corr_syn, "corr_syn"), (diff, "corr_diff")]:
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(mat, annot=True, fmt=".2f", cmap="coolwarm",
                center=0 if name != "corr_diff" else None,
                cbar_kws={"label": "corr" if name != "corr_diff" else "|diff|"})
    ax.set_title(name.replace("_", " ").title())
    plt.tight_layout()
    plt.savefig(FIG / f"{name}.png", dpi=150, bbox_inches="tight")
    plt.close()

# flag large diffs
flagged = [(i, j, diff.loc[i, j]) for i in diff.index for j in diff.columns
           if i < j and diff.loc[i, j] > 0.1]
print("Correlations with |diff| > 0.1:")
for i, j, v in flagged:
    print(f"  {i} vs {j}: {v:.3f}")

# ----------------------------------------------------------------------------
# 5. Statistical similarity tests
# ----------------------------------------------------------------------------
print("\n--- Kolmogorov–Smirnov test (real vs synthetic) ---")
for c in num_cols:
    ks, p = stats.ks_2samp(real[c].dropna(), syn[c].dropna())
    print(f"  {c:>16}: KS={ks:.4f}  p={p:.4e}")

# Chi-square on playlist_genre
rt = real["playlist_genre"].value_counts()
st = syn["playlist_genre"].value_counts().reindex(rt.index).fillna(0)
chi2, pchi, dof, _ = stats.chi2_contingency(pd.concat([rt, st], axis=1).T.values)
print(f"\nChi-square playlist_genre: chi2={chi2:.2f}  p={pchi:.4e}  dof={dof}")

# Wasserstein
print("\n--- Wasserstein distance ---")
for c in ["track_popularity","danceability","energy"]:
    w = stats.wasserstein_distance(real[c], syn[c])
    print(f"  {c}: {w:.4f}")

# Jensen-Shannon divergence
print("\n--- Jensen–Shannon divergence ---")
for c in ["valence", "tempo"]:
    lo = min(real[c].min(), syn[c].min()); hi = max(real[c].max(), syn[c].max())
    bins = np.linspace(lo, hi, 50)
    p, _ = np.histogram(real[c], bins=bins, density=True)
    q, _ = np.histogram(syn[c],  bins=bins, density=True)
    p = p / p.sum(); q = q / q.sum()
    js = jensenshannon(p, q)
    print(f"  {c}: JS={js:.4f}")

# ----------------------------------------------------------------------------
# 6. Privacy / novelty check
# ----------------------------------------------------------------------------
match_cols = num_cols + ["playlist_genre", "playlist_subgenre"]
real_match = real[match_cols].copy()
syn_match  = syn[match_cols].copy()
real_match[num_cols] = real_match[num_cols].round(4)
syn_match[num_cols]  = syn_match[num_cols].round(4)
real_keys = set(map(tuple, real_match.itertuples(index=False, name=None)))
syn_keys  = set(map(tuple, syn_match.itertuples(index=False, name=None)))
overlap   = len(real_keys & syn_keys)
print(f"\nExact-row overlap (on {len(match_cols)} cols, 4 dp): "
      f"{overlap} rows  ({100*overlap/len(syn):.4f}%)")
print("\nPart 3 complete.\n")