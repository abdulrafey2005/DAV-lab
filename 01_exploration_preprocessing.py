# ============================================================
# DAV Final Lab Project — PART 1
# Dataset Documentation + Exploration + Preprocessing
# Course: Data Analysis & Visualization | Fall 2026
# Dataset: Spotify Songs (TidyTuesday 2020)
# ============================================================

# ── Standard imports ─────────────────────────────────────────
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from pathlib import Path

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 30)
pd.set_option("display.width", 120)
pd.set_option("display.float_format", "{:.4f}".format)

# ── Output directories ───────────────────────────────────────
DATA_DIR    = Path("data")
FIG_DIR     = Path("figures") / "quality"
DATA_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

SAVE_FIG = True   # set False to skip saving


def savefig(name: str):
    if SAVE_FIG:
        path = FIG_DIR / name
        plt.savefig(path, dpi=150, bbox_inches="tight")
        print(f"  [saved] {path}")
    plt.close()


# ════════════════════════════════════════════════════════════
# ── SECTION 0 — Dataset Documentation Page ──────────────────
# ════════════════════════════════════════════════════════════
print("=" * 70)
print("DATASET DOCUMENTATION")
print("=" * 70)

DOC = """
TITLE        : Spotify Songs — Audio Features & Popularity
DOMAIN       : Music / Entertainment Analytics
SOURCE       : TidyTuesday 2020-01-21
               https://raw.githubusercontent.com/rfordatascience/tidytuesday
               /main/data/2020/2020-01-21/spotify_songs.csv
PURPOSE      : Explore how audio characteristics (danceability, energy,
               valence, tempo, etc.) relate to track popularity and differ
               across genres; generate and evaluate synthetic counterpart.

RECORDS      : ~32,833 rows (pre-cleaning)
ATTRIBUTES   : 23 columns
  Numerical  : track_popularity, danceability, energy, key, loudness,
               speechiness, acousticness, instrumentalness, liveness,
               valence, tempo, duration_ms
  Categorical: playlist_genre, playlist_subgenre, mode, track_id,
               track_name, track_artist, track_album_id,
               track_album_name, playlist_name, playlist_id
  Date       : track_album_release_date

COLUMN DESCRIPTIONS
  track_id               str   Spotify track identifier
  track_name             str   Track title
  track_artist           str   Primary artist name
  track_popularity       int   Popularity score 0–100 (Spotify algorithm)
  track_album_id         str   Album identifier
  track_album_name       str   Album title
  track_album_release_date str Album release date (YYYY or YYYY-MM-DD)
  playlist_name          str   Name of the playlist the track appears in
  playlist_id            str   Playlist identifier
  playlist_genre         str   Genre label (pop/rap/rock/r&b/edm/latin)
  playlist_subgenre      str   Sub-genre label
  danceability           float Suitability for dancing (0–1)
  energy                 float Perceptual intensity & activity (0–1)
  key                    int   Musical key (0–11, Pitch Class notation)
  loudness               float Mean loudness in dB (typically –60 to 0)
  mode                   int   Modality: 1 = major, 0 = minor
  speechiness            float Presence of spoken words (0–1)
  acousticness           float Confidence the track is acoustic (0–1)
  instrumentalness       float Predicts no vocals (0–1)
  liveness               float Presence of audience (0–1)
  valence                float Musical positiveness (0–1)
  tempo                  float Estimated BPM
  duration_ms            int   Track length in milliseconds

REASON FOR SELECTION
  Real-world, well-documented music dataset with a healthy mix of
  numerical audio features and categorical genre labels — ideal for
  multivariate EDA, synthetic data generation (SDV Gaussian Copula),
  and cross-genre comparison.

FIVE ANALYTICAL QUESTIONS
  Q1. Which audio features (danceability, energy, valence) most strongly
      predict track popularity?
  Q2. How do audio characteristics differ across genres
      (pop, rap, edm, r&b, latin, rock)?
  Q3. Have musical trends (tempo, valence, energy) shifted over release years?
  Q4. Do high-speechiness tracks cluster into distinct sub-groups
      (spoken word vs rap)?
  Q5. Is the synthetic data's genre-to-audio-feature correlation structure
      faithful to the real data?
"""
print(DOC)


# ════════════════════════════════════════════════════════════
# ── SECTION 1 — Load Raw Data ───────────────────────────────
# ════════════════════════════════════════════════════════════
print("=" * 70)
print("SECTION 1 — Raw Data Loading")
print("=" * 70)

URL = ("https://raw.githubusercontent.com/rfordatascience/tidytuesday"
       "/main/data/2020/2020-01-21/spotify_songs.csv")

raw_path = DATA_DIR / "spotify_original.csv"

if raw_path.exists():
    print(f"  Loading cached copy from {raw_path}")
    raw_df = pd.read_csv(raw_path)
else:
    print(f"  Downloading from: {URL}")
    raw_df = pd.read_csv(URL)
    raw_df.to_csv(raw_path, index=False)
    print(f"  Saved untouched copy → {raw_path}")

print(f"\n  Shape: {raw_df.shape}")
print("\n  dtypes:\n", raw_df.dtypes.to_string())
print("\n  .describe() (numerical):")
print(raw_df.describe().T.to_string())
print("\n  nunique per column:")
print(raw_df.nunique().to_string())


# ════════════════════════════════════════════════════════════
# ── SECTION 2 — Raw Exploration ─────────────────────────────
# ════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("SECTION 2 — Raw Exploration")
print("=" * 70)

# Missing values
missing = raw_df.isnull().sum()
print("\n  Missing values per column:")
print(missing[missing > 0].to_string() if missing.any() else "  None")

# Duplicate rows
n_dups = raw_df.duplicated().sum()
print(f"\n  Exact duplicate rows: {n_dups}")

# Categorical unique values
cat_cols = ["playlist_genre", "playlist_subgenre", "mode", "key"]
for col in cat_cols:
    print(f"\n  Unique values — {col}: {sorted(raw_df[col].unique())}")


# ════════════════════════════════════════════════════════════
# ── SECTION 3 — Cleaning ────────────────────────────────────
# ════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("SECTION 3 — Cleaning")
print("=" * 70)

df = raw_df.copy()
preprocessing_log = []   # list of dicts

# 3-A  Drop exact duplicate rows
before = len(df)
df = df.drop_duplicates()
after  = len(df)
dropped_dups = before - after
preprocessing_log.append({
    "Step": "Drop exact duplicates",
    "Rows Affected": dropped_dups,
    "Reason": "Same track appearing in multiple playlists with identical values "
              "would inflate feature distributions and bias statistical summaries."
})
print(f"\n  Duplicate rows dropped : {dropped_dups}  (before={before}, after={after})")

# 3-B  Handle missing values
text_cols_missing = ["track_name", "track_artist", "track_album_name"]
for col in text_cols_missing:
    n_miss = df[col].isnull().sum()
    if n_miss > 0:
        df = df.dropna(subset=[col])
        preprocessing_log.append({
            "Step": f"Drop rows with null {col}",
            "Rows Affected": n_miss,
            "Reason": f"< 5 rows missing in {col}; negligible loss, safer than imputation."
        })
        print(f"  Dropped {n_miss} rows with null {col}")
    else:
        print(f"  No nulls in {col}")

# 3-C  Fix data types
#  parse release date, extract release_year & release_month
df["track_album_release_date"] = pd.to_datetime(
    df["track_album_release_date"], errors="coerce"
)
df["release_year"]  = df["track_album_release_date"].dt.year.astype("Int64")
df["release_month"] = df["track_album_release_date"].dt.month.astype("Int64")
preprocessing_log.append({
    "Step": "Parse track_album_release_date → datetime",
    "Rows Affected": df["release_year"].isna().sum(),
    "Reason": "Enables trend analysis over time; NaT kept for incomplete dates."
})
print(f"\n  release_year  NaTs: {df['release_year'].isna().sum()}")
print(f"  release_month NaTs: {df['release_month'].isna().sum()}")

#  Ensure audio features are float64
audio_features = [
    "danceability", "energy", "loudness", "speechiness",
    "acousticness", "instrumentalness", "liveness", "valence",
    "tempo", "duration_ms", "track_popularity"
]
for col in audio_features:
    df[col] = df[col].astype("float64")

#  mode and key remain int (ordinal)
df["mode"] = df["mode"].astype("int64")
df["key"]  = df["key"].astype("int64")

preprocessing_log.append({
    "Step": "Cast audio features to float64; mode/key to int64",
    "Rows Affected": 0,
    "Reason": "Ensure consistent numeric dtype for SDV and sklearn compatibility."
})
print("  dtypes fixed for all audio features")
print(f"\n  DataFrame shape after cleaning: {df.shape}")


# ════════════════════════════════════════════════════════════
# ── SECTION 4 — Outlier Detection & Handling ────────────────
# ════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("SECTION 4 — Outlier Detection & Winsorization (IQR method)")
print("=" * 70)

outlier_cols = [
    "track_popularity", "loudness", "tempo",
    "duration_ms", "speechiness", "instrumentalness", "liveness"
]

MULTIPLIER = 1.5

# ---- Boxplots BEFORE ----
fig, axes = plt.subplots(2, 4, figsize=(18, 8))
axes = axes.flatten()
for i, col in enumerate(outlier_cols):
    axes[i].boxplot(df[col].dropna(), vert=True, patch_artist=True,
                    boxprops=dict(facecolor="#4C9BE8", color="#1a1a2e"),
                    medianprops=dict(color="#ff6b6b", linewidth=2))
    axes[i].set_title(f"{col}\n(before)", fontsize=9)
    axes[i].tick_params(labelsize=8)
axes[-1].set_visible(False)
fig.suptitle("Boxplots — Before Winsorization", fontsize=13, fontweight="bold")
plt.tight_layout()
savefig("boxplots_before.png")

# ---- Winsorize ----
fence_info = {}
for col in outlier_cols:
    Q1  = df[col].quantile(0.25)
    Q3  = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lo  = Q1 - MULTIPLIER * IQR
    hi  = Q3 + MULTIPLIER * IQR
    n_lo = (df[col] < lo).sum()
    n_hi = (df[col] > hi).sum()
    df[col] = df[col].clip(lower=lo, upper=hi)
    fence_info[col] = {"Q1": Q1, "Q3": Q3, "IQR": IQR, "lo": lo, "hi": hi,
                       "capped_low": int(n_lo), "capped_high": int(n_hi)}
    total = n_lo + n_hi
    preprocessing_log.append({
        "Step": f"Winsorize {col}",
        "Rows Affected": total,
        "Reason": f"IQR fences [{lo:.2f}, {hi:.2f}]; "
                  f"cap preserves row count while limiting extreme values."
    })
    print(f"  {col:<22}  lo={lo:>8.2f}  hi={hi:>8.2f}  "
          f"capped_low={n_lo}  capped_high={n_hi}")

# ---- Boxplots AFTER ----
fig, axes = plt.subplots(2, 4, figsize=(18, 8))
axes = axes.flatten()
for i, col in enumerate(outlier_cols):
    axes[i].boxplot(df[col].dropna(), vert=True, patch_artist=True,
                    boxprops=dict(facecolor="#6BCB77", color="#1a1a2e"),
                    medianprops=dict(color="#ff6b6b", linewidth=2))
    axes[i].set_title(f"{col}\n(after)", fontsize=9)
    axes[i].tick_params(labelsize=8)
axes[-1].set_visible(False)
fig.suptitle("Boxplots — After Winsorization (1.5×IQR cap)", fontsize=13, fontweight="bold")
plt.tight_layout()
savefig("boxplots_after.png")


# ════════════════════════════════════════════════════════════
# ── SECTION 5 — Feature Engineering ────────────────────────
# ════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("SECTION 5 — Feature Engineering")
print("=" * 70)

# 1. energy_danceability_ratio
df["energy_danceability_ratio"] = (
    df["energy"] / (df["danceability"] + 1e-6)
)
preprocessing_log.append({
    "Step": "Create energy_danceability_ratio",
    "Rows Affected": len(df),
    "Reason": "Captures 'energetic but not danceable' tracks; "
              "+1e-6 avoids division by zero."
})

# 2. acoustic_vs_electric
df["acoustic_vs_electric"] = df["acousticness"] - (1 - df["energy"])
preprocessing_log.append({
    "Step": "Create acoustic_vs_electric",
    "Rows Affected": len(df),
    "Reason": "Positive = naturally acoustic; negative = electronic. "
              "Useful for genre clustering."
})

# 3. duration_min
df["duration_min"] = df["duration_ms"] / 60_000
preprocessing_log.append({
    "Step": "Create duration_min",
    "Rows Affected": len(df),
    "Reason": "Human-readable track length for visualizations."
})

# 4. decade
df["decade"] = (np.floor(df["release_year"].astype("float") / 10) * 10).astype("Int64")
preprocessing_log.append({
    "Step": "Create decade",
    "Rows Affected": len(df),
    "Reason": "Coarser time aggregation for decade-level trend analysis."
})

print(f"  New columns: energy_danceability_ratio, acoustic_vs_electric, "
      f"duration_min, decade")
print(f"\n  Sample of engineered features:")
print(df[["track_name", "energy_danceability_ratio",
          "acoustic_vs_electric", "duration_min", "decade"]].head(5).to_string(index=False))


# ════════════════════════════════════════════════════════════
# ── SECTION 6 — Preprocessing Log ──────────────────────────
# ════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("SECTION 6 — Preprocessing Log")
print("=" * 70)

log_df = pd.DataFrame(preprocessing_log)
print("\n", log_df.to_string(index=False))


# ════════════════════════════════════════════════════════════
# ── SECTION 7 — Save Cleaned Data ───────────────────────────
# ════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("SECTION 7 — Save Outputs")
print("=" * 70)

cleaned_path = DATA_DIR / "spotify_cleaned.csv"
df.to_csv(cleaned_path, index=False)
print(f"  spotify_cleaned.csv  saved → {cleaned_path}")
print(f"  Final shape: {df.shape}")
print(f"  Columns: {list(df.columns)}")


# ════════════════════════════════════════════════════════════
# ── SECTION 8 — Quick Distribution Plots (cleaned) ──────────
# ════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("SECTION 8 — Distribution Plots (cleaned data)")
print("=" * 70)

num_cols = [
    "track_popularity", "danceability", "energy", "loudness",
    "speechiness", "acousticness", "instrumentalness",
    "liveness", "valence", "tempo", "duration_min"
]

fig, axes = plt.subplots(3, 4, figsize=(20, 13))
axes = axes.flatten()
palette = sns.color_palette("husl", len(num_cols))

for i, col in enumerate(num_cols):
    ax = axes[i]
    sns.histplot(df[col].dropna(), kde=True, ax=ax,
                 color=palette[i], edgecolor="white", linewidth=0.4)
    ax.set_title(col, fontsize=9, fontweight="bold")
    ax.set_xlabel("")
    ax.tick_params(labelsize=7)

axes[-1].set_visible(False)
fig.suptitle("Feature Distributions — Cleaned Spotify Data", fontsize=14, fontweight="bold")
plt.tight_layout()
savefig("distributions_cleaned.png")
print("  Saved distributions_cleaned.png")

# Genre bar chart
fig, ax = plt.subplots(figsize=(9, 5))
genre_counts = df["playlist_genre"].value_counts()
bars = ax.bar(genre_counts.index, genre_counts.values,
              color=sns.color_palette("Set2", len(genre_counts)),
              edgecolor="white")
for bar, v in zip(bars, genre_counts.values):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 60,
            f"{v:,}", ha="center", va="bottom", fontsize=9)
ax.set_title("Track Count by Genre — Cleaned Data", fontsize=13, fontweight="bold")
ax.set_xlabel("Genre"); ax.set_ylabel("Count")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))
plt.tight_layout()
savefig("genre_distribution.png")
print("  Saved genre_distribution.png")

# Correlation heatmap
fig, ax = plt.subplots(figsize=(13, 10))
corr = df[num_cols].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
            center=0, linewidths=0.5, ax=ax,
            annot_kws={"size": 7})
ax.set_title("Correlation Heatmap — Cleaned Numerical Features",
             fontsize=13, fontweight="bold")
plt.tight_layout()
savefig("correlation_heatmap.png")
print("  Saved correlation_heatmap.png")


# ════════════════════════════════════════════════════════════
# ── FINAL SUMMARY ───────────────────────────────────────────
# ════════════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("PART 1 COMPLETE — SUMMARY")
print("=" * 70)
print(f"""
  Raw rows loaded     : {len(raw_df):>7,}
  After deduplication : {len(raw_df) - dropped_dups:>7,}
  After null-row drops: {len(df):>7,}
  Final columns       : {df.shape[1]}

  New derived features : energy_danceability_ratio, acoustic_vs_electric,
                         duration_min, decade

  Outputs
  -------
  data/spotify_original.csv  — untouched download
  data/spotify_cleaned.csv   — cleaned + engineered features
  figures/quality/boxplots_before.png
  figures/quality/boxplots_after.png
  figures/quality/distributions_cleaned.png
  figures/quality/genre_distribution.png
  figures/quality/correlation_heatmap.png
""")

print("  Preprocessing Log Table:")
print(log_df.to_string(index=False))
