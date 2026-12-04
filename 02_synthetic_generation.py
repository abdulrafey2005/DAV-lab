"""
DAV Final Lab — Part 2
Synthetic data generation via SDV Gaussian Copula.
Inputs :  data/spotify_cleaned.csv
Outputs:  data/spotify_synthetic.csv
"""

from pathlib import Path
import warnings
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"

from sdv.single_table import GaussianCopulaSynthesizer
from sdv.metadata import SingleTableMetadata

# ----------------------------------------------------------------------------
# Load cleaned data
# ----------------------------------------------------------------------------
df = pd.read_csv(DATA / "spotify_cleaned.csv",
                 parse_dates=["track_album_release_date"])
print(f"Cleaned data shape: {df.shape}")

# ----------------------------------------------------------------------------
# Columns we model directly (base features); derived features re-computed
# after synthesis so they stay internally consistent.
# ----------------------------------------------------------------------------
DERIVED = ["energy_danceability_ratio", "acoustic_vs_electric",
           "duration_min", "decade", "release_year", "release_month"]
base = df.drop(columns=DERIVED).copy()

categorical = ["track_name", "track_artist", "track_album_name",
               "playlist_name", "playlist_id",
               "playlist_genre", "playlist_subgenre"]
id_cols     = ["track_id", "track_album_id"]         # treated as sdtype='id'
numerical   = ["track_popularity", "danceability", "energy", "key",
               "loudness", "mode", "speechiness", "acousticness",
               "instrumentalness", "liveness", "valence", "tempo", "duration_ms"]
datetime_col = "track_album_release_date"

# ----------------------------------------------------------------------------
# Metadata
# ----------------------------------------------------------------------------
metadata = SingleTableMetadata()
metadata.detect_from_dataframe(base)

# override sdtypes
for c in numerical:      metadata.update_column(c, sdtype="numerical")
for c in categorical:    metadata.update_column(c, sdtype="categorical")
for c in id_cols:        metadata.update_column(c, sdtype="id")
metadata.update_column(datetime_col, sdtype="datetime", datetime_format="%Y-%m-%d")

print("\nMetadata sdtypes:")
for col, info in metadata.to_dict()["columns"].items():
    print(f"  {col}: {info['sdtype']}")

# ----------------------------------------------------------------------------
# Fit
# ----------------------------------------------------------------------------
print("\nFitting GaussianCopulaSynthesizer ...")
synth = GaussianCopulaSynthesizer(
    metadata,
    enforce_min_max_values=True,
    default_distribution="norm",
)
synth.fit(base)

# ----------------------------------------------------------------------------
# Generate — same number of rows
# ----------------------------------------------------------------------------
n_rows = len(base)
np.random.seed(SEED)
synthetic = synth.sample(num_rows=n_rows)
print(f"Generated synthetic rows: {len(synthetic)}")

# ----------------------------------------------------------------------------
# Post-generation: validate + clamp + re-derive engineered features
# ----------------------------------------------------------------------------
if "track_album_release_date" in synthetic.columns:
    synthetic["track_album_release_date"] = pd.to_datetime(
        synthetic["track_album_release_date"], errors="coerce")

# clamp bounds
unit_cols   = ["danceability","energy","speechiness","acousticness",
               "instrumentalness","liveness","valence"]
for c in unit_cols:
    synthetic[c] = synthetic[c].clip(0.0, 1.0)
synthetic["track_popularity"] = synthetic["track_popularity"].clip(0, 100)
synthetic["tempo"]            = synthetic["tempo"].clip(lower=0.0)
synthetic["duration_ms"]      = synthetic["duration_ms"].clip(lower=1000.0)
synthetic["key"]              = synthetic["key"].round().clip(0, 11).astype(int)
synthetic["mode"]             = synthetic["mode"].round().clip(0, 1).astype(int)

# Re-derive engineered features so they are internally consistent
synthetic["release_year"]  = synthetic["track_album_release_date"].dt.year
synthetic["release_month"] = synthetic["track_album_release_date"].dt.month
synthetic["decade"]        = (synthetic["release_year"] // 10) * 10
synthetic["duration_min"]  = synthetic["duration_ms"] / 60000.0
synthetic["energy_danceability_ratio"] = (
    synthetic["energy"] / (synthetic["danceability"] + 1e-6))
synthetic["acoustic_vs_electric"] = (
    synthetic["acousticness"] - (1 - synthetic["energy"]))

# align columns with real
synthetic = synthetic[df.columns.tolist()]

# sanity checks
print("\nPost-generation sanity checks")
print("  nulls:                ", int(synthetic.isna().sum().sum()))
print("  unit-range violations:", int(((synthetic[unit_cols] < 0) |
                                        (synthetic[unit_cols] > 1)).sum().sum()))
print("  negative tempo:       ", int((synthetic["tempo"] < 0).sum()))
print("  nonpositive duration: ", int((synthetic["duration_ms"] <= 0).sum()))

synthetic.to_csv(DATA / "spotify_synthetic.csv", index=False)
print(f"\nSaved → {DATA/'spotify_synthetic.csv'}  shape={synthetic.shape}")

# ----------------------------------------------------------------------------
# Methodology write-up (printed for pasting into notebook Markdown)
# ----------------------------------------------------------------------------
print("""
============================================================
METHODOLOGY WRITE-UP — Gaussian Copula (SDV)
============================================================
Method chosen        : GaussianCopulaSynthesizer (SDV).
Reason               : Each column's marginal is fitted independently; a
                       Gaussian copula captures the inter-variable
                       correlation matrix. Handles mixed (numeric +
                       categorical + datetime) tables well — essential
                       because genre/subgenre must co-occur with audio
                       features realistically. CTGAN is slower and
                       overkill for a 23-column table with 30k rows.
Numerical columns    : Marginal distribution fitted per column (Gaussian);
                       min/max enforced via enforce_min_max_values=True.
Categorical columns  : Frequency-based marginal sampling; co-occurrence
                       with other columns preserved through the copula.
Relationships        : Pearson correlation structure captured by the
                       Gaussian copula correlation matrix.
Invalid values       : enforce_min_max_values=True prevents rank/range
                       leakage; post-hoc clipping applied for hard bounds
                       ([0,1] features, [0,100] popularity, >0 tempo/duration).
Seed                 : 42 (numpy + synthesizer).
Derived features     : re-engineered AFTER synthesis so
                       energy_danceability_ratio, acoustic_vs_electric,
                       duration_min and decade remain consistent with
                       their base columns.
High-cardinality IDs : track_id and track_album_id are marked sdtype='id'
                       — they are pure identifiers and are not used in any
                       analytical question, so learning them would be
                       wasted computation. All other columns marked as in
                       the plan.
============================================================
""")
print("Part 2 complete.\n")