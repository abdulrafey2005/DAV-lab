# DAV Final Lab Project — Spotify Songs: Real vs Synthetic Data Analysis

**Course:** Data Analysis & Visualization | **Semester:** Fall 2026
**Dataset:** Spotify Songs (TidyTuesday 2020) | **Total Marks:** 100

---

## 📌 Project Overview

This project demonstrates an end-to-end data analysis workflow on the **Spotify Songs** dataset, covering:

1. **Exploration & Preprocessing** — clean and engineer features from the raw Spotify dataset
2. **Synthetic Data Generation** — reproduce the dataset faithfully using a Gaussian Copula model (SDV)
3. **Quality Evaluation** — statistically validate the synthetic data against the real data
4. **Three Scenario Analyses** — Real / Synthetic / Combined datasets
5. **Comparative Analysis** — how the three scenarios differ and where they agree
6. **Advanced Analysis** — hypothesis testing, Pearson vs Spearman correlation, PCA
7. **Power BI Dashboards** — 4-page interactive dashboard (Real, Synthetic, Combined, Comparison)
8. **Report & Presentation** — full documentation, findings, and limitations

The core research question: **can a synthetic dataset faithfully replace the real dataset for analytical purposes without compromising insights?**

---

## 📂 Dataset

| Property | Detail |
|---|---|
| **Name** | Spotify Songs (TidyTuesday) |
| **Source URL** | https://raw.githubusercontent.com/rfordatascience/tidytuesday/main/data/2020/2020-01-21/spotify_songs.csv |
| **Original rows** | ~32,833 |
| **Original columns** | 23 |
| **Numerical attributes** | `track_popularity`, `danceability`, `energy`, `key`, `loudness`, `speechiness`, `acousticness`, `instrumentalness`, `liveness`, `valence`, `tempo`, `duration_ms` |
| **Categorical attributes** | `playlist_genre`, `playlist_subgenre`, `mode`, `track_name`, `track_artist`, `playlist_name`, etc. |
| **Date column** | `track_album_release_date` |

**Five analytical questions:**
1. Which audio features most strongly predict track popularity?
2. How do audio characteristics differ across genres?
3. Have musical trends shifted over release years?
4. Do high-speechiness tracks cluster into distinct subgroups?
5. Is the synthetic data's genre-to-audio-feature correlation faithful to the real data?

---

## 🛠️ Environment & Requirements

### Python (≥ 3.9)

```text
pandas>=2.0
numpy>=1.24
matplotlib>=3.7
seaborn>=0.12
scipy>=1.10
scikit-learn>=1.3
sdv>=1.10,<2
reportlab>=4.0
python-pptx>=1.0
```

Install:

```bash
pip install -r requirements.txt
```

### Power BI

- **Power BI Desktop** — version **2.128.x or newer** (any 2024/2025 release works)
- Download: https://powerbi.microsoft.com/desktop/

### OS

Tested on Windows 11, macOS 14, and Ubuntu 22.04. No OS-specific dependencies.

---

## 📁 Project Structure

```
project/
├── data/
│   ├── spotify_original.csv        ← untouched download (saved by Part 1)
│   ├── spotify_cleaned.csv         ← cleaned + engineered (Part 1)
│   ├── spotify_synthetic.csv       ← synthetic data (Part 2)
│   ├── spotify_combined.csv        ← Real + Synthetic (Part 4)
│   └── preprocessing_log.csv       ← audit trail of every cleaning step
├── notebooks/
│   ├── 01_exploration_preprocessing.py
│   ├── 02_synthetic_generation.py
│   ├── 03_quality_evaluation.py
│   ├── 04_scenario_analysis.py
│   ├── 05_comparative_analysis.py
│   └── 06_advanced_analysis.py
├── figures/
│   ├── quality/          ← real vs synthetic diagnostics
│   ├── real/             ← Scenario 1 charts + key_findings.txt
│   ├── synthetic/        ← Scenario 2 charts + key_findings.txt
│   ├── combined/         ← Scenario 3 charts + key_findings.txt
│   └── comparative/      ← cross-scenario comparison + advanced analysis
├── powerbi/
│   ├── spotify_analysis.pbix
│   └── powerbi_export.pdf
├── report/
│   └── final_report.pdf
├── presentation/
│   └── presentation.pptx
├── requirements.txt
├── progress.md
└── README.md
```

---

## 🚀 How to Run — Step by Step

### 1. Clone / extract the project

```bash
cd project/
```

### 2. Create a virtual environment (recommended)

```bash
python -m venv venv
source venv/bin/activate           # macOS / Linux
# OR
venv\Scripts\activate.bat          # Windows
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Python pipeline — **in order**

Each script is self-contained and writes its outputs to `data/` and `figures/`.
**Do not skip or reorder** — later scripts depend on earlier outputs.

```bash
python notebooks/01_exploration_preprocessing.py
python notebooks/02_synthetic_generation.py
python notebooks/03_quality_evaluation.py
python notebooks/04_scenario_analysis.py
python notebooks/05_comparative_analysis.py
python notebooks/06_advanced_analysis.py
```

Expected runtime on a modern laptop:

| Script | Approx. runtime |
|---|---|
| 01 | ~30 s |
| 02 | ~2–4 min (SDV fit is the bottleneck) |
| 03 | ~1 min |
| 04 | ~3 min (many charts) |
| 05 | ~1 min |
| 06 | ~2 min |

Total: **~10 minutes** end-to-end.

> 💡 **Tip:** Each script prints a summary at the end (`Part N complete.`) plus the answers/results of any statistical tests. Capture the console output if you want to reproduce the report tables.

### 5. Open the Power BI dashboard

1. Launch **Power BI Desktop**.
2. Open `powerbi/spotify_analysis.pbix`.
3. If prompted for a data source path, point to:
   - `data/spotify_cleaned.csv`
   - `data/spotify_synthetic.csv`
   - `data/spotify_combined.csv`
4. Click **Refresh** (Home → Refresh) to reload the CSVs after any re-run of the Python pipeline.
5. Navigate the four pages:
   - **Page 1 — Real Dataset**
   - **Page 2 — Synthetic Dataset**
   - **Page 3 — Combined Dataset**
   - **Page 4 — Comparison** (includes Python-generated heatmaps inserted as images from `figures/comparative/`)

### 6. View the report / presentation

- `report/final_report.pdf` — full 15–25 page write-up
- `presentation/presentation.pptx` — 10–12 minute deck
- `powerbi/powerbi_export.pdf` — static export of all four dashboard pages

---

## 🔬 Methodology Summary

### Preprocessing (Part 1)

- Dropped exact duplicates (identical tracks appearing across playlists)
- Dropped the <5 rows with missing `track_name` / `track_artist` / `track_album_name`
- Parsed `track_album_release_date` → datetime, extracted `release_year` and `release_month`
- Cast all audio features to `float64`; kept `key` and `mode` as `int`
- **Winsorized** outliers at 1.5×IQR fences for `track_popularity`, `loudness`, `tempo`, `duration_ms`, `speechiness`, `instrumentalness`, `liveness` — preserves row count and rare-genre representation
- Engineered four derived features:
  - `energy_danceability_ratio`
  - `acoustic_vs_electric`
  - `duration_min`
  - `decade`

### Synthetic Generation (Part 2)

- **Method:** SDV `GaussianCopulaSynthesizer`
- **Why:** preserves per-column marginals *and* the inter-column correlation matrix; handles mixed types (numerical, categorical, datetime) cleanly; faster than CTGAN
- **Seed:** `42` (both `numpy.random.seed` and SDV defaults)
- `enforce_min_max_values=True` prevents out-of-range sampling
- Derived features (`energy_danceability_ratio`, `acoustic_vs_electric`, `duration_min`, `decade`) are **re-derived after synthesis** so they remain mathematically consistent with their base columns
- Hard bounds clamped: unit features to `[0, 1]`, popularity to `[0, 100]`, tempo/duration to positive values

### Quality Evaluation (Part 3)

Statistical tests applied **Real vs Synthetic**:
- **Kolmogorov–Smirnov** (per numerical column)
- **Chi-square** on `playlist_genre`
- **Wasserstein distance** on `track_popularity`, `danceability`, `energy`
- **Jensen–Shannon divergence** on `valence`, `tempo`
- **Exact-row overlap** check for privacy/novelty

### Advanced Analysis (Part 6)

- **Hypothesis testing:** Welch t-test, Mann–Whitney U, Chi-square
- **Correlation:** Pearson vs Spearman on key pairs `(energy, loudness)`, `(danceability, valence)`, `(acousticness, energy)`
- **PCA:** 11 standardized audio features → 2D projection, overlaid Real vs Synthetic

---

## 📊 Key Outputs at a Glance

| File | What it contains |
|---|---|
| `data/preprocessing_log.csv` | Every cleaning step + rows affected + reason |
| `figures/quality/descriptive_stats.csv` | Mean / median / std / var / min / max / Q1 / Q3 — Real vs Synthetic |
| `figures/quality/corr_diff.png` | Element-wise absolute correlation difference heatmap |
| `figures/quality/dist_<feature>.png` | 11 histogram + KDE overlays |
| `figures/real/key_findings.txt` | 6+ statistical findings with figure references |
| `figures/synthetic/key_findings.txt` | Same structure, synthetic data |
| `figures/combined/key_findings.txt` | Same structure, combined data |
| `figures/comparative/comparison_table.csv` | Mean/median/std/min/max × {Real, Synthetic, Combined} |
| `figures/comparative/summary_matrix.csv` | Metric × scenario summary matrix |
| `figures/comparative/written_answers.txt` | 7 written Q&A responses |
| `figures/comparative/adv_correlation_results.csv` | Pearson + Spearman per pair per dataset |
| `figures/comparative/adv_pca_scatter.png` | PCA overlay showing Real/Synthetic overlap |
| `figures/comparative/adv_pca_loadings.png` | PCA component loadings heatmap |

---

## ⚠️ Known Deviations from the Plan

Three intentional deviations were made during implementation. They should be **mentioned in the report's "Methodology" and "Discussion" sections**:

1. **`track_id` and `track_album_id` marked as `sdtype='id'` (not `categorical`)** in SDV metadata.
   - *Reason:* They are pure identifiers with ~30,000 unique values each. Marking them categorical would inflate the copula's internal correlation matrix to thousands of dimensions without adding any analytical value. No analysis question uses these columns as predictors.

2. **Derived features re-computed *after* synthesis** (`energy_danceability_ratio`, `acoustic_vs_electric`, `duration_min`, `decade`, `release_year`, `release_month`).
   - *Reason:* If SDV learns these directly, they may become inconsistent with the base columns (e.g., `duration_min` not equal to `duration_ms / 60000`). Recomputing guarantees internal consistency.

3. **`key` and `mode` modeled as numerical** in SDV, then rounded and clipped to valid integer ranges `[0, 11]` and `[0, 1]` post-generation.
   - *Reason:* The plan specifies they should be kept as `int` for SDV, but the Gaussian Copula produces continuous values, so post-hoc rounding is required.

---

## 📝 Power BI — DAX Measures Reference

The `.pbix` file implements these measures (minimum 6 required by rubric):

```dax
Mean_Popularity       = AVERAGE(spotify[track_popularity])
Std_Popularity        = STDEV.P(spotify[track_popularity])
Mean_Danceability     = AVERAGE(spotify[danceability])
Mean_Energy           = AVERAGE(spotify[energy])
Track_Count           = COUNTROWS(spotify)
Mean_Valence_By_Source = CALCULATE(
    AVERAGE(spotify[valence]),
    ALLEXCEPT(spotify, spotify[Data_Source])
)
```

---

## 🐛 Troubleshooting

| Issue | Fix |
|---|---|
| `ModuleNotFoundError: sdv` | `pip install sdv` (or reinstall requirements.txt) |
| SDV fit is very slow | Reduce the dataset with `df.sample(10000)` before fitting — but results will be less faithful |
| `KeyError: 'track_album_release_date'` | Ensure Part 1 script ran successfully before Part 2 |
| Power BI can't find CSVs after moving project | File → Options → Data source settings → change path |
| Charts in `figures/` look empty | Increase `bbox_inches="tight"` — already set in all scripts; check disk space |
| `UserWarning: tight_layout` | Harmless — ignore |

---

## 👥 Team

| Role | Name | ID |
|---|---|---|
| Data preparation, SDV, evaluation,Scenario analysis | abdul rafey | 24i-2589 |
| comparative analysis ,Power BI dashboards, report, presentation | Murtaza shah | 24i-2579 |

---

## 📜 License & Attribution

- **Dataset:** TidyTuesday 2020-01-21 (CC0 for code, dataset credit: Spotify / TidyTuesday)
- **SDV library:** MIT License — https://github.com/sdv-dev/SDV
- **Project code:** For academic use only (DAV Final Lab, Fall 2026)

---

## 📚 References

1. Patki, N., Wedge, R., & Veeramachaneni, K. (2016). *The Synthetic Data Vault.* IEEE DSAA.
2. TidyTuesday. (2020). *Spotify Songs dataset.* https://github.com/rfordatascience/tidytuesday/tree/main/data/2020/2020-01-21
3. SDV Documentation. https://docs.sdv.dev/sdv
4. Jolliffe, I. T. (2002). *Principal Component Analysis.* Springer.
5. Conover, W. J. (1999). *Practical Nonparametric Statistics.* Wiley.

---

**Last updated:** Part 6 completed — awaiting Power BI, report, and presentation completion.