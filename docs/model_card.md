# Model Card — Higgs Boson Classification (ATLAS Simulated Data)

## Model summary

- **Task:** binary classification of simulated ATLAS collision events into
  Higgs-boson signal (`Label = s`) versus Standard Model background
  (`Label = b`).
- **Input:** 45 numeric features per event — 30 candidate measurements from the
  dataset (13 derived `DER_` quantities and 17 primary `PRI_` quantities:
  tau, lepton, missing transverse energy, and jets) plus 15 engineered physics
  features (wrapped azimuthal differences, jet-system variables, transverse
  masses, MET ratios, and jet-availability indicators).
- **Output:** probability that the event is signal. A decision threshold is
  selected on validation data by maximising the weighted Approximate Median
  Significance (AMS, see *Evaluation protocol*); it is not fixed at 0.5.
- **Model families:** (1) gradient-boosted / forest tree ensembles selected by
  randomized search, and (2) PyTorch neural networks (MLP, ResNet-MLP,
  FT-Transformer) trained from scratch. Both tracks share the same splits,
  features, and evaluation protocol.

## Intended use

- Research and teaching benchmark on the ATLAS HiggsML challenge dataset,
  including a controlled tree-vs-deep-learning comparison.
- **Not** intended for real experimental discovery claims: the data are Monte
  Carlo simulation, and all significance values describe this simulation only.

## Data

- **Source:** ATLAS Higgs Boson Machine Learning Challenge, CERN Open Data
  Portal, DOI `10.7483/OPENDATA.ATLAS.ZBP2.M5T8`.
- **Size:** 818,238 events × 35 columns (279,560 signal / 538,678 background
  unweighted).
- **Splits (stratified by label, seed 37):** train 490,942 (60%),
  validation 163,648 (20%), test 163,648 (20%); signal share 34.17% unweighted
  in every split. `EventId` sets are disjoint.
- **Missing values:** the sentinel `-999` marks structurally absent jet
  kinematics (leading-jet features missing iff `PRI_jet_num < 1`; subleading
  iff `PRI_jet_num < 2`; 70.9% of events for subleading quantities).
  `DER_mass_MMC` is separately missing in 15.2% of events, more often for
  background (21.4%) than signal (3.3%). Cleaning converts `-999` to NaN in
  exactly the configured sentinel columns; tree boosters keep the NaN natively,
  deep networks use median imputation plus missingness indicators (fit on
  train only). Rows and the high-missingness jet columns are never dropped.
- **Weights:** `Weight` is an event weight for evaluation only (weighted
  signal share is 0.168%). It is strongly label-dependent and is therefore
  excluded from the feature matrix, as are `EventId` and `KaggleSet`. Training
  itself is unweighted in both tracks.

## Classic (tree) models

Randomized search over four families on train only (screening subsample
150,000 rows, 3-fold CV, scoring = negative log-loss; 24 + 20 + 16 + 8 trials
for HistGradientBoosting, LightGBM, XGBoost, RandomForest). The top-5 by CV
score were refit on the full training set. RandomForest's best CV score
(−0.36979) did not reach the top-5.

| Rank | Model | CV score | Val AUC (unweighted) | Test log-loss (weighted) | Test AUC (weighted) | Test AP (weighted) | Test AMS | Threshold |
|---|---|---|---|---|---|---|---|---|
| 1 | LightGBM | −0.35321 | 0.913 | 0.1815 | 0.931 | 0.062 | 1.628 | 0.833 |
| 2 | XGBoost | −0.35336 | 0.914 | 0.1809 | 0.931 | 0.064 | 1.622 | 0.839 |
| 3 | XGBoost | −0.35349 | 0.914 | 0.1798 | 0.931 | 0.064 | 1.624 | 0.820 |
| 4 | LightGBM | −0.35392 | 0.914 | 0.1804 | 0.931 | 0.061 | 1.607 | 0.822 |
| 5 | HistGradientBoosting | −0.35462 | 0.913 | 0.1815 | 0.931 | 0.062 | 1.622 | 0.842 |

Selected hyperparameters (best model, rank 1): LightGBM `learning_rate=0.03`,
`n_estimators=300`, `num_leaves=63`, `max_depth=-1`, `min_child_samples=20`,
`subsample=0.8`, `colsample_bytree=1.0`, `reg_lambda=5.0`,
`class_weight=None`. Full parameters for all five are recorded in the
generated `artifacts/model_artifacts/model_metadata.json`.

## Deep-learning models

Preprocessing per network: median imputation + one missingness indicator per
column that had NaN in training (15 indicator columns; network input dim = 60),
robust scaling (median/IQR from train), clipping to ±10. Training: AdamW,
`BCEWithLogitsLoss` (unweighted), cosine schedule, gradient clipping, early
stopping on validation log-loss. Eleven configurations were screened on a
150,000-row stratified subsample (MLP 4, ResNet 4, FT-Transformer 3); the best
variant per architecture was refit on the full training set. A temperature
scaling calibration was fit on validation logits (T = 1.027 MLP, 0.983 ResNet,
1.073 FT-Transformer). The probability-averaging ensemble was evaluated but
**not** kept: it did not beat the best single model on validation.

| Architecture (finalist) | Trainable params | Test log-loss (weighted) | Test AUC (weighted) | Test AP (weighted) | Test AMS | Threshold | Test log-loss / AUC (unweighted) |
|---|---|---|---|---|---|---|---|
| **MLP** 256-128-64, dropout 0.3 | 56,833 | **0.1791** | **0.932** | 0.062 | 1.623 | 0.836 | 0.3463 / 0.915 |
| ResNet-MLP (width 256, 3 blocks, dropout 0.25) | 414,209 | 0.1892 | 0.931 | 0.061 | 1.619 | 0.842 | 0.3483 / 0.914 |
| FT-Transformer (d=96, 4 heads, 2 layers) | 190,785 | 0.1881 | 0.931 | 0.057 | 1.585 | 0.823 | 0.3471 / 0.914 |

## Evaluation protocol

- Thresholds are chosen per model on **validation** by maximising weighted AMS
  with `b_reg = 10`: `AMS = sqrt(2·((s+b+b_reg)·ln(1+s/(b+b_reg)) − s))`, where
  `s`/`b` are weighted yields above threshold.
- Headline test metrics are **weighted** (`sample_weight = Weight`); unweighted
  validation/test metrics are reported alongside for comparability with the
  tree metadata. Test data were used once per track, after all selection and
  threshold decisions were frozen.
- Weighted average precision must be read against the weighted prevalence of
  0.168%: values around 0.06 are roughly 35× the trivial baseline.

## Comparison and observations

- All eight final models are statistically close. The best deep model (MLP)
  has the lowest weighted test log-loss (0.1791) and marginally the highest
  weighted test AUC (0.932 vs 0.931); the best tree model has the highest test
  AMS (1.628 vs 1.623). These differences are within noise for 163,648 test
  events.
- The FT-Transformer did not outperform the much simpler MLP despite roughly
  3× the parameters and an order of magnitude more training time.
- Per-jet-multiplicity performance of the best deep model on test
  (weighted, at its validation-chosen threshold):

  | `PRI_jet_num` | Events | AUC (weighted) | Log-loss (weighted) | AMS |
  |---|---|---|---|---|
  | 0 | 65,434 | 0.938 | 0.157 | 1.126 |
  | 1 | 50,803 | 0.914 | 0.222 | 0.750 |
  | 2 | 33,011 | 0.926 | 0.247 | 0.793 |
  | 3 | 14,400 | 0.919 | 0.197 | 0.343 |

## Limitations

- Simulated data from a 2014 challenge; detector conditions, selection cuts,
  and the weighted signal fraction of the real experiment differ.
- The missingness mechanism of `DER_mass_MMC` cannot be proven MAR or MNAR
  from observed data; it is handled by retaining NaN (trees) or NaN +
  indicator (networks), which preserves its information without assuming a
  mechanism.
- Optimal AMS thresholds are high (≈0.82–0.84) because weighted signal is
  rare; unthresholded probabilities, not hard labels, are the primary output.
- Deep training used a Pascal-generation GPU (Quadro P520, sm_61) with the
  CUDA 12.6 PyTorch build; newer hardware should use a current build. On CPU
  alone the full deep-learning schedule would take days.

## Reproducibility

- Entrypoints: `programs.pipeline_scripts.run_pipeline` (tree track) and
  `programs.pipeline_scripts.run_dl` (deep track); environment gate:
  `programs.pipeline_scripts.check_dl_env`. All settings live in
  `config/config.yaml`; the seed is 37 throughout.
- Generated evidence (regenerated by the pipelines, not version-controlled):
  `artifacts/model_artifacts/model_metadata.json` and `metrics.json` for the
  tree track; `artifacts/deep_learning/screening_summary.json`, per-architecture
  `model_config.json`/`history.json`, `metrics.json`, and `dl_metrics.json`
  for the deep track. Every number in the tables above traces to those files.
- Training wall times on the development machine (12-core CPU, Quadro P520):
  tree track ≈ 1 h 39 min; deep track ≈ 7 h 13 min.
