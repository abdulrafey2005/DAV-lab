"""
DAV Final Lab — Part 4
Scenario analyses (Real / Synthetic / Combined).
Outputs:  data/spotify_combined.csv,
          figures/real/, figures/synthetic/, figures/combined/,
          figures/*/key_findings.txt
"""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)
sns.set_theme(style="whitegrid")

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
FIG  = ROOT / "figures"

real = pd.read_csv(DATA / "spotify_cleaned.csv")
syn  = pd.read_csv(DATA / "spotify_synthetic.csv")
real["Data_Source"] = "Real"
syn["Data_Source"]  = "Synthetic"
combined = pd.concat([real, syn], ignore_index=True)
combined.to_csv(DATA / "spotify_combined.csv", index=False)

num_cols = ["track_popularity","danceability","energy","loudness","speechiness",
            "acousticness","instrumentalness","liveness","valence","tempo",
            "duration_ms"]
cat_cols = ["playlist_genre","playlist_subgenre","mode","key","decade"]

# ----------------------------------------------------------------------------
# Helper: save + close
# ----------------------------------------------------------------------------
def save(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)

# ----------------------------------------------------------------------------
# MAIN REUSABLE ANALYZER
# ----------------------------------------------------------------------------
def analyze_dataset(df, label, out_dir):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    tag = label.lower()
    df = df.copy()

    # --- UNIVARIATE NUMERIC TABLE ------------------------------------------
    stats_tbl = df[num_cols].agg(["mean","median","std",
                                  lambda x: x.quantile(.25),
                                  lambda x: x.quantile(.75),
                                  "skew"]).T
    stats_tbl.columns = ["mean","median","std","Q1","Q3","skew"]
    stats_tbl["mode"] = df[num_cols].mode().iloc[0]
    stats_tbl.to_csv(out_dir / f"univariate_stats_{tag}.csv")

    # --- CATEGORICAL FREQUENCIES -------------------------------------------
    freq_rows = []
    for c in cat_cols:
        vc = df[c].value_counts(dropna=False)
        for k, v in vc.items():
            freq_rows.append({"column": c, "value": k,
                              "count": v, "pct": 100*v/len(df)})
    pd.DataFrame(freq_rows).to_csv(out_dir / f"categorical_freq_{tag}.csv",
                                   index=False)

    # --- UNIVARIATE PLOTS --------------------------------------------------
    for c in num_cols:
        fig, ax = plt.subplots(figsize=(7, 4))
        sns.histplot(df[c], kde=True, bins=40, color="tab:blue", ax=ax)
        ax.set_title(f"{label} — {c}")
        save(fig, out_dir / f"hist_{c}.png")

    # boxplots of all num_cols
    fig, ax = plt.subplots(figsize=(14, 5))
    sns.boxplot(data=df[num_cols], ax=ax)
    ax.set_title(f"{label} — boxplots (all numerical)")
    plt.xticks(rotation=45, ha="right")
    save(fig, out_dir / "boxplots_all.png")

    # genre bar + donut
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    vc = df["playlist_genre"].value_counts()
    sns.barplot(x=vc.index, y=vc.values, ax=ax1, palette="viridis")
    ax1.set_title(f"{label} — genre counts"); ax1.tick_params(axis="x", rotation=30)
    ax2.pie(vc.values, labels=vc.index, autopct="%1.1f%%",
            colors=sns.color_palette("viridis", len(vc)), startangle=90,
            wedgeprops=dict(width=0.4))
    ax2.set_title(f"{label} — genre proportions")
    save(fig, out_dir / "genre_bar_donut.png")

    # --- BIVARIATE ---------------------------------------------------------
    pairs = [("danceability", "track_popularity", "scatter"),
             ("energy", "loudness", "scatter"),
             ("playlist_genre", "valence", "box"),
             ("playlist_genre", "danceability", "bar")]
    for x, y, kind in pairs:
        fig, ax = plt.subplots(figsize=(8, 5))
        if kind == "scatter":
            sns.scatterplot(data=df, x=x, y=y, alpha=0.25, ax=ax)
            # regression line
            m, b = np.polyfit(df[x].fillna(0), df[y].fillna(0), 1)
            xs = np.linspace(df[x].min(), df[x].max(), 100)
            ax.plot(xs, m*xs + b, color="red", lw=2,
                    label=f"y = {m:.3f}x + {b:.2f}")
            ax.legend()
        elif kind == "box":
            sns.boxplot(data=df, x=x, y=y, ax=ax)
            ax.tick_params(axis="x", rotation=30)
        else:
            sns.barplot(data=df, x=x, y=y, ax=ax, estimator=np.mean,
                        errorbar=None)
            ax.tick_params(axis="x", rotation=30)
        ax.set_title(f"{label} — {y} vs {x}")
        save(fig, out_dir / f"bivar_{y}_vs_{x}.png")

    # correlation heatmap
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(df[num_cols].corr(), annot=True, fmt=".2f",
                cmap="coolwarm", center=0, ax=ax)
    ax.set_title(f"{label} — correlation matrix")
    save(fig, out_dir / "corr_heatmap.png")

    # --- MULTIVARIATE ------------------------------------------------------
    # pair plot
    sub = df[["danceability","energy","valence","acousticness","playlist_genre"]].dropna()
    g = sns.pairplot(sub, hue="playlist_genre", corner=True, plot_kws={"alpha": 0.25})
    g.fig.suptitle(f"{label} — pair plot", y=1.02)
    g.savefig(out_dir / "pairplot.png", dpi=120, bbox_inches="tight"); plt.close()

    # bubble chart
    fig, ax = plt.subplots(figsize=(9, 6))
    sample = df.sample(min(3000, len(df)), random_state=SEED)
    sc = ax.scatter(sample["tempo"], sample["energy"],
                    s=sample["track_popularity"]*2 + 5,
                    c=pd.factorize(sample["playlist_genre"])[0],
                    alpha=0.55, cmap="tab10")
    ax.set_xlabel("tempo"); ax.set_ylabel("energy")
    ax.set_title(f"{label} — tempo vs energy (bubble = popularity, colour = genre)")
    save(fig, out_dir / "bubble_tempo_energy.png")

    # faceted histogram
    g = sns.displot(df, x="danceability", col="playlist_genre",
                    col_wrap=3, kde=True, height=3, aspect=1.2, color="steelblue")
    g.fig.suptitle(f"{label} — danceability per genre", y=1.02)
    g.savefig(out_dir / "facet_danceability_genre.png", dpi=120, bbox_inches="tight")
    plt.close()

    # --- TRENDS ------------------------------------------------------------
    if "release_year" in df.columns:
        trend = df.dropna(subset=["release_year"]).groupby("release_year").agg(
            energy=("energy","mean"),
            valence=("valence","mean"),
            danceability=("danceability","mean"),
            count=("track_popularity","size")).reset_index()

        fig, ax = plt.subplots(figsize=(10, 5))
        for c in ["energy","valence","danceability"]:
            ax.plot(trend["release_year"], trend[c], label=c, lw=2)
        ax.set_title(f"{label} — audio features by year"); ax.legend()
        save(fig, out_dir / "trend_audio_year.png")

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(trend["release_year"], trend["count"], marker="o", color="steelblue")
        ax.set_title(f"{label} — tracks per release year")
        save(fig, out_dir / "trend_volume_year.png")

        seas = df.dropna(subset=["release_month"]).groupby("release_month").agg(
            danceability=("danceability","mean"),
            energy=("energy","mean")).reset_index()
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(seas["release_month"], seas["danceability"], marker="o", label="danceability")
        ax.plot(seas["release_month"], seas["energy"],       marker="s", label="energy")
        ax.set_xticks(range(1, 13)); ax.set_xlabel("month")
        ax.set_title(f"{label} — monthly seasonality"); ax.legend()
        save(fig, out_dir / "trend_monthly.png")

    # --- KEY FINDINGS ------------------------------------------------------
    lines = []
    vc_genre = df["playlist_genre"].value_counts()
    lines.append(f"1) Most common genre: {vc_genre.index[0]} "
                 f"({vc_genre.iloc[0]} rows, {100*vc_genre.iloc[0]/len(df):.1f}%)"
                 "  [see genre_bar_donut.png]")
    mean_dance = df.groupby("playlist_genre")["danceability"].mean().sort_values(ascending=False)
    lines.append(f"2) Most danceable genre: {mean_dance.index[0]} "
                 f"(mean={mean_dance.iloc[0]:.3f})  [see bivar_danceability_vs_playlist_genre.png]")
    mean_energy = df.groupby("playlist_genre")["energy"].mean().sort_values(ascending=False)
    lines.append(f"3) Most energetic genre: {mean_energy.index[0]} "
                 f"(mean={mean_energy.iloc[0]:.3f})  [see corr_heatmap.png]")
    r, p = stats.pearsonr(df["energy"], df["loudness"])
    lines.append(f"4) energy–loudness Pearson r = {r:.3f} (p={p:.2e})  "
                 "[see bivar_loudness_vs_energy.png]")
    r2, p2 = stats.pearsonr(df["danceability"], df["valence"])
    lines.append(f"5) danceability–valence Pearson r = {r2:.3f} (p={p2:.2e})  "
                 "[see corr_heatmap.png]")
    # ANOVA across genres for danceability
    groups = [g["danceability"].values for _, g in df.groupby("playlist_genre")]
    F, pF = stats.f_oneway(*groups)
    lines.append(f"6) One-way ANOVA danceability by genre: F = {F:.2f}, p = {pF:.2e}  "
                 "[see bivar_danceability_vs_playlist_genre.png]")

    with open(out_dir / "key_findings.txt", "w") as f:
        f.write(f"KEY FINDINGS — {label}\n" + "="*60 + "\n")
        for ln in lines:
            f.write(ln + "\n")
    print(f"\n[{label}] key findings:")
    for ln in lines: print("  ", ln)

# ----------------------------------------------------------------------------
# Run for all three scenarios
# ----------------------------------------------------------------------------
analyze_dataset(real,     "Real",      FIG / "real")
analyze_dataset(syn,      "Synthetic", FIG / "synthetic")
analyze_dataset(combined, "Combined",  FIG / "combined")

# ----------------------------------------------------------------------------
# Combined-specific extra plot: energy–loudness relationship by source
# ----------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(9, 5))
for src, color in [("Real","tab:blue"), ("Synthetic","tab:orange")]:
    sub = combined[combined["Data_Source"] == src]
    ax.scatter(sub["energy"], sub["loudness"], s=8, alpha=0.2, color=color, label=src)
    m, b = np.polyfit(sub["energy"], sub["loudness"], 1)
    xs = np.linspace(sub["energy"].min(), sub["energy"].max(), 50)
    ax.plot(xs, m*xs + b, color=color, lw=2)
ax.set_title("Combined — energy vs loudness by source")
ax.legend()
save(fig, FIG / "combined" / "combined_energy_loudness.png")

print("\nPart 4 complete.\n")