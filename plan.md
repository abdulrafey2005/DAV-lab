# DAV Final Lab Project — Execution Plan
**Course:** Data Analysis & Visualization | **Semester:** Fall 2026  
**Dataset:** Spotify Songs (TidyTuesday 2020) | **Total Marks:** 100

---

## Dataset Overview

| Property | Detail |
|---|---|
| Source | https://raw.githubusercontent.com/rfordatascience/tidytuesday/main/data/2020/2020-01-21/spotify_songs.csv |
| Rows | ~32,833 |
| Columns | 23 |
| Numerical Attributes | 11 (track_popularity, danceability, energy, key, loudness, speechiness, acousticness, instrumentalness, liveness, valence, tempo, duration_ms) |
| Categorical Attributes | 6+ (playlist_genre, playlist_subgenre, mode, track_name, track_artist, playlist_name) |
| Date Column | track_album_release_date |

**Five Analytical Questions:**
1. Which audio features (danceability, energy, valence) most strongly predict track popularity?
2. How do audio characteristics differ across genres (pop, rap, edm, r&b, latin, rock)?
3. Have musical trends (tempo, valence, energy) shifted over release years?
4. Do high-speechiness tracks cluster into distinct sub-groups (spoken word vs rap)?
5. Is the synthetic data's genre-to-audio-feature correlation structure faithful to the real data?

---

## Project Parts

---

## PART 1 — Dataset Documentation + Exploration + Preprocessing
**Rubric Weight:** 15 marks  
**Deliverables:** `01_exploration_preprocessing.ipynb`, `spotify_cleaned.csv`

### Tasks
1. **Dataset Documentation Page** (put at top of notebook as Markdown)
   - Title, domain, source link, purpose
   - Record & attribute count
   - Description + dtype of every column
   - Reason for selection
   - 5 analytical questions

2. **Raw Data Exploration**
   - Load CSV, print `.shape`, `.dtypes`, `.describe()`, `.nunique()`
   - Count missing values per column
   - Count duplicate rows
   - Print unique values for categorical columns

3. **Cleaning**
   - Drop exact duplicate rows (justify: identical track in multiple playlists shouldn't bias distributions)
   - Handle missing values:
     - `track_name`, `track_artist`, `track_album_name`: drop rows (< 5 rows missing, negligible)
     - Document counts in preprocessing log
   - Fix data types:
     - Parse `track_album_release_date` → datetime; extract `release_year`, `release_month`
     - Ensure all audio features are float64
     - `mode` and `key` → keep as int (ordinal, not truly categorical for SDV)

4. **Outlier Detection & Handling**
   - Apply IQR method on: `track_popularity`, `loudness`, `tempo`, `duration_ms`, `speechiness`, `instrumentalness`, `liveness`
   - Plot boxplots before/after
   - Decision: **cap** outliers at 1.5×IQR fence (Winsorize) — preserves row count, retains data for rare genres
   - Justify in preprocessing log

5. **Feature Engineering** (at least 2 derived attributes)
   - `energy_danceability_ratio` = energy / (danceability + 1e-6) → captures "energetic but not danceable" tracks
   - `acoustic_vs_electric` = acousticness - (1 - energy) → positive = naturally acoustic, negative = electronic
   - `duration_min` = duration_ms / 60000 → human-readable version for plots
   - `decade` = floor(release_year / 10) * 10 → for trend analysis

6. **Preprocessing Log**
   - Table: what changed | rows affected | reason

### Output Files
- `data/spotify_original.csv` (untouched copy)
- `data/spotify_cleaned.csv`

---

## PART 2 — Synthetic Data Generation
**Rubric Weight:** 19 marks  
**Deliverables:** `02_synthetic_generation.ipynb`, `spotify_synthetic.csv`

### Method: Gaussian Copula (SDV)
**Why:** Gaussian Copula models each column's marginal distribution independently, then uses a copula to preserve the inter-variable correlation structure. It handles mixed (numerical + categorical) data well, which is essential here because genre and subgenre are categorical and must maintain realistic co-occurrence with audio features. CTGAN could also work but is slower and overkill for 23 columns.

### Tasks
1. **Install / import SDV**
   ```python
   from sdv.single_table import GaussianCopulaSynthesizer
   from sdv.metadata import SingleTableMetadata
   ```

2. **Define metadata**
   - Mark categorical columns: `track_id`, `track_name`, `track_artist`, `track_album_id`, `track_album_name`, `playlist_name`, `playlist_id`, `playlist_genre`, `playlist_subgenre`
   - Mark datetime: `track_album_release_date`
   - Mark numerical: all 11 audio features + `track_popularity`

3. **Fit synthesizer**
   ```python
   synthesizer = GaussianCopulaSynthesizer(metadata, enforce_min_max_values=True)
   synthesizer.fit(cleaned_df)
   ```
   - Fixed seed: `synthesizer = GaussianCopulaSynthesizer(metadata, enforce_min_max_values=True, default_distribution='gaussian')`
   - Set numpy seed: `np.random.seed(42)`

4. **Generate same number of rows as cleaned dataset**

5. **Post-generation validation**
   - Check for nulls
   - Verify no invalid values: danceability/energy/etc. in [0,1], tempo > 0, duration_ms > 0, track_popularity in [0,100]
   - Clamp any boundary violations

6. **Methodology write-up** (Markdown cell in notebook)
   - Method chosen + reason
   - How numerical columns generated (marginal distribution fitting)
   - How categorical columns generated (frequency-based with copula dependency)
   - How column relationships preserved (correlation matrix via copula)
   - Invalid value prevention (enforce_min_max_values=True + post-hoc clamp)
   - Seed: 42

### Output Files
- `data/spotify_synthetic.csv`

---

## PART 3 — Synthetic Data Quality Evaluation
**Rubric Weight:** 10 marks  
**Deliverables:** Section in `03_quality_evaluation.ipynb`, figures in `figures/quality/`

### Tasks
1. **Descriptive statistics table** (Real vs Synthetic)
   - For each numerical column: mean, median, std, variance, min, max, Q1, Q3
   - Side-by-side DataFrame, export as table image

2. **Numerical distribution plots**
   - Histogram + KDE overlay (real = blue, synthetic = orange) for each audio feature
   - Violin plots comparing real vs synthetic per column

3. **Categorical distributions**
   - Side-by-side bar charts for `playlist_genre` and `playlist_subgenre`
   - Mode distribution (0 vs 1)

4. **Correlation heatmaps**
   - Real correlation heatmap
   - Synthetic correlation heatmap
   - Absolute difference heatmap (highlight columns where |diff| > 0.1)

5. **Statistical similarity tests**
   - **Kolmogorov-Smirnov test** on each numerical column (real vs synthetic); report KS statistic + p-value
   - **Chi-square test** on `playlist_genre` distribution
   - **Wasserstein distance** (earth mover's distance) on `track_popularity`, `danceability`, `energy`
   - **Jensen-Shannon divergence** on `valence`, `tempo`
   - Interpret each result — does the p-value indicate the distributions are statistically similar?

6. **Privacy / novelty check**
   - Report count of synthetic rows that are exact duplicates of any real row
   - Report as percentage

### Output Files
- `figures/quality/` — all plot images saved as PNG

---

## PART 4 — Three Scenario Analyses (Python portion)
**Rubric Weight:** 7 + 7 + 7 = 21 marks  
**Deliverables:** `04_scenario_analysis.ipynb`, `data/spotify_combined.csv`, `figures/real/`, `figures/synthetic/`, `figures/combined/`

### Setup
- Build a reusable `analyze_dataset(df, label)` function that runs all required analysis so it can be called once per scenario
- Create combined dataset:
  ```python
  real_df['Data_Source'] = 'Real'
  synthetic_df['Data_Source'] = 'Synthetic'
  combined_df = pd.concat([real_df, synthetic_df], ignore_index=True)
  ```

### Scenario 1 & 2 Analysis (run for Real, then Synthetic)

**Univariate:**
- Mean, median, mode, std, Q1, Q3, skewness for all numerical columns
- Frequency + % for `playlist_genre`, `playlist_subgenre`, `mode`, `key`, `decade`
- Charts: histogram + KDE for each audio feature, boxplots, bar chart for genre, **donut chart** for genre proportions

**Bivariate (at least 4 pairs):**
- `danceability` vs `track_popularity` (scatter)
- `energy` vs `loudness` (scatter — expected strong positive correlation)
- `playlist_genre` vs `valence` (grouped box plot)
- `playlist_genre` vs `danceability` (grouped bar chart — mean per genre)
- Correlation heatmap of all numerical columns

**Multivariate (at least 3 patterns):**
- Pair plot: `danceability`, `energy`, `valence`, `acousticness` colored by `playlist_genre`
- Bubble chart: `tempo` (x) vs `energy` (y), bubble size = `track_popularity`, color = `playlist_genre`
- Faceted histogram: `danceability` distribution per `playlist_genre`

**Trends:**
- Line chart: mean `energy`, `valence`, `danceability` by `release_year` (yearly trends)
- Line chart: track count by year (volume trend)
- Seasonality: monthly average `danceability` and `energy`

**Key Findings:** Minimum 5 per scenario (observation + stat evidence + figure ref + significance)

### Scenario 3 — Combined Dataset (additional requirements)
- Overall statistics summary
- Group comparison by `Data_Source`: means, distributions, category proportions
- Relationship comparison: does energy-loudness correlation stay the same across sources?
- Outlier analysis: does combining shift variance or introduce extremes?
- Required plots:
  - Combined histogram (hue = Data_Source)
  - Grouped box plots per Data_Source
  - Violin plots (Real vs Synthetic per feature)
  - Grouped bar charts (genre counts by Data_Source)
  - Combined correlation heatmap
  - Scatter plot colored by Data_Source
  - Multivariate plot (pair plot colored by Data_Source)
  - Overall statistical comparison chart (bar chart of means: Real vs Synthetic vs Combined)

### Output Files
- `data/spotify_combined.csv`
- `figures/real/`, `figures/synthetic/`, `figures/combined/`

---

## PART 5 — Comparative Analysis (All Three Scenarios)
**Rubric Weight:** 13 marks  
**Deliverables:** `05_comparative_analysis.ipynb`, `figures/comparative/`

### Tasks
1. **Comparison table**: mean, median, std, min, max for every important numerical variable × {Real, Synthetic, Combined}

2. **Summary matrix table** (rows = metric, columns = comparison):

| Metric | Real vs Synthetic | Combined Effect |
|---|---|---|
| Mean | ... | ... |
| Variance | ... | ... |
| Distribution Shape | ... | ... |
| Categorical Proportions | ... | ... |
| Correlation | ... | ... |
| Outliers | ... | ... |
| Trends | ... | ... |
| Analytical Patterns | ... | ... |

3. **Written answers** to these questions:
   - How similar are real and synthetic data?
   - Which numerical column differs most? Which categorical column matches best?
   - Are correlations and trends preserved?
   - How does combining affect mean, std, outliers?
   - Which scenario best represents the population?
   - Limitations of Gaussian Copula method
   - Can synthetic data replace real data for analysis?

4. **Python charts** (save to `figures/comparative/`):
   - Three-way distribution plot (overlapping KDE for Real, Synthetic, Combined)
   - Mean/median/std bar charts per scenario
   - Comparative box plots
   - Side-by-side correlation matrices
   - Categorical distribution comparison (grouped bar)
   - Scatter with fitted lines (danceability vs popularity) for all 3 scenarios

> **Note for Power BI:** Mirror the Python comparison charts as a dedicated "Comparison" page in the .pbix with a scenario slicer. Add Python-generated heatmaps as images.

---

## PART 6 — Advanced Analysis (Python)
**Rubric Weight:** 4 marks  
**Deliverables:** `06_advanced_analysis.ipynb`  
**Requirement:** At least 3 of the following

### Selected Tasks (do all 3):

**1. Hypothesis Testing**
- **t-test**: Compare mean `track_popularity` between real and synthetic → H₀: means are equal
- **Mann-Whitney U**: Compare `danceability` distributions (non-parametric alternative)
- **Chi-square**: Compare `playlist_genre` distributions (real vs synthetic)
- Report: test statistic, p-value, interpretation (statistical vs practical significance)

**2. Correlation Analysis**
- Pearson correlation on key pairs: (energy, loudness), (danceability, valence), (acousticness, energy)
- Spearman correlation on the same pairs (rank-based, more robust to outliers)
- Compare Pearson vs Spearman results between real and synthetic datasets

**3. PCA**
- Run PCA on 11 numerical audio features (standardize first with StandardScaler)
- 2D scatter: PC1 vs PC2, colored by dataset (Real = blue, Synthetic = orange)
- Overlay both datasets on same plot
- Report explained variance ratio for PC1 and PC2
- Interpretation: do real and synthetic points overlap? Are the principal components similar?

---

## PART 7 — Power BI Dashboards
**Rubric Weight:** 10 marks  
**Deliverables:** `spotify_analysis.pbix`, `powerbi_export.pdf`

### Pages (4 pages + consistent layout)

**Page 1 — Real Dataset**
- KPI cards: Total Tracks, Mean Popularity, Mean Danceability, Mean Energy
- Histogram (popularity distribution)
- Bar chart: Mean Danceability per Genre
- Donut chart: Genre proportion
- Box-style visual or matrix: Audio features summary
- Slicer: `playlist_genre`, `playlist_subgenre`, `decade`

**Page 2 — Synthetic Dataset** (identical layout to Page 1)
- Same KPI cards but on synthetic data
- Same charts, same slicers
- Visually comparable to Page 1

**Page 3 — Combined Dataset**
- KPI cards: Total Tracks (Real + Synthetic), counts per Data_Source
- Clustered bar chart: Genre count by Data_Source
- Grouped box-style: Audio feature means by Data_Source
- Scatter (use Python image): colored by Data_Source
- Slicer: `Data_Source`, `playlist_genre`

**Page 4 — Comparison**
- Three-way bar chart: Mean popularity for Real vs Synthetic vs Combined
- Mean/std comparison table (matrix visual)
- Side-by-side correlation matrix images (from Python)
- Categorical proportion comparison bar charts
- Slicer: select which scenario to highlight

### DAX Measures (minimum 6)
```
Mean_Popularity = AVERAGE(spotify[track_popularity])
Std_Popularity = STDEV.P(spotify[track_popularity])
Mean_Danceability = AVERAGE(spotify[danceability])
Mean_Energy = AVERAGE(spotify[energy])
Track_Count = COUNTROWS(spotify)
Mean_Valence_By_Source = CALCULATE(AVERAGE(spotify[valence]), ALLEXCEPT(spotify, spotify[Data_Source]))
```

---

## PART 8 — Report, Presentation & Viva
**Rubric Weight:** 4 marks  
**Deliverables:** `final_report.pdf`, `presentation.pptx`, `README.md`

### Report Structure (15–25 pages, Arial/TNR 12pt)
1. Title Page
2. Abstract (300 words)
3. Introduction
4. Dataset Description
5. Preprocessing (with preprocessing log table)
6. Synthetic Data Generation (methodology write-up)
7. Synthetic Data Quality
8. Scenario 1 — Real Dataset Analysis
9. Scenario 2 — Synthetic Dataset Analysis
10. Scenario 3 — Combined Dataset Analysis
11. Comparative Analysis
12. Advanced Analysis
13. Power BI Dashboard Screenshots + Interpretations
14. Discussion and Limitations
15. Conclusion
16. References
17. Appendix (preprocessing log, full stat tables)

### README.md Contents
- Project overview
- Dataset source URL
- Library versions (pandas, numpy, matplotlib, seaborn, scipy, sklearn, sdv)
- Power BI Desktop version
- Steps to run notebooks (order: 01 → 02 → 03 → 04 → 05 → 06)
- Steps to open .pbix (load CSVs from data/ folder, refresh)

### Presentation (10–12 minutes)
1. Dataset intro + questions (1 min)
2. Preprocessing decisions (1 min)
3. Synthetic generation method (2 min)
4. Quality evaluation highlights (1 min)
5. Live Power BI demo — 3 pages (3 min)
6. Comparative analysis key findings (2 min)
7. Advanced analysis results (1 min)
8. Limitations + conclusion (1 min)

---

## Execution Order & File Structure

```
project/
├── data/
│   ├── spotify_original.csv        ← untouched download
│   ├── spotify_cleaned.csv         ← Part 1 output
│   ├── spotify_synthetic.csv       ← Part 2 output
│   └── spotify_combined.csv        ← Part 4 output
├── notebooks/
│   ├── 01_exploration_preprocessing.ipynb
│   ├── 02_synthetic_generation.ipynb
│   ├── 03_quality_evaluation.ipynb
│   ├── 04_scenario_analysis.ipynb
│   ├── 05_comparative_analysis.ipynb
│   └── 06_advanced_analysis.ipynb
├── figures/
│   ├── quality/
│   ├── real/
│   ├── synthetic/
│   ├── combined/
│   └── comparative/
├── powerbi/
│   ├── spotify_analysis.pbix
│   └── powerbi_export.pdf
├── report/
│   └── final_report.pdf
├── presentation/
│   └── presentation.pptx
└── README.md
```

---

## Progress Tracker
# DAV Final Lab — Progress Tracker

| Part | Task | Status |
|---|---|---|
| 1 | Dataset documentation | ✅ Complete (`01_exploration_preprocessing.py`) |
| 1 | Raw exploration | ✅ Complete |
| 1 | Cleaning + outlier handling | ✅ Complete |
| 1 | Feature engineering | ✅ Complete |
| 1 | Preprocessing log | ✅ `data/preprocessing_log.csv` |
| 2 | SDV setup + metadata | ✅ Complete (`02_synthetic_generation.py`) |
| 2 | Gaussian Copula fit + generate | ✅ Complete |
| 2 | Validation + clamp | ✅ Complete |
| 3 | Descriptive stats comparison | ✅ Complete (`03_quality_evaluation.py`) |
| 3 | Distribution plots | ✅ `figures/quality/` |
| 3 | Statistical tests (KS, chi², Wasserstein, JS) | ✅ Complete |
| 3 | Privacy check | ✅ Complete |
| 4 | Reusable `analyze_dataset()` function | ✅ Complete (`04_scenario_analysis.py`) |
| 4 | Scenario 1 — Real analysis | ✅ Complete → `figures/real/` |
| 4 | Scenario 2 — Synthetic analysis | ✅ Complete → `figures/synthetic/` |
| 4 | Scenario 3 — Combined analysis | ✅ Complete → `figures/combined/` |
| 5 | Comparative tables + charts | ✅ Complete (`05_comparative_analysis.py`) |
| 5 | Written answers | ✅ `figures/comparative/written_answers.txt` |
| 6 | Hypothesis testing | ✅ Complete (`06_advanced_analysis.py`) |
| 6 | Correlation analysis (Pearson + Spearman) | ✅ Complete |
| 6 | PCA | ✅ Complete |
| 7 | Power BI — Page 1 Real | ✅ Manual (data ready: `data/spotify_cleaned.csv`) |
| 7 | Power BI — Page 2 Synthetic | ✅ Manual (data ready: `data/spotify_synthetic.csv`) |
| 7 | Power BI — Page 3 Combined | ✅ Manual (data ready: `data/spotify_combined.csv`) |
| 7 | Power BI — Page 4 Comparison | ✅ Manual (use images from `figures/comparative/`) |
| 7 | DAX measures (6 minimum) | ✅ Manual (see plan §7) |
| 8 | Final report | ✅ Manual (all charts + CSVs produced) |
| 8 | Presentation + README | ✅ Manual |
