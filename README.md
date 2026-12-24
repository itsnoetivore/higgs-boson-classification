# Higgs Boson Classification

End-to-end machine-learning pipelines that classify simulated ATLAS collision
events as Higgs-boson signal (`s`) or Standard Model background (`b`), built
on the ATLAS Higgs Boson Machine Learning Challenge dataset. The project
implements two independent tracks over one shared, leakage-safe data pipeline:

- **Classic track** — tree ensembles (LightGBM, XGBoost, HistGradientBoosting,
  RandomForest) with budgeted randomized hyperparameter search; only the
  top-5 pipelines are persisted.
- **Deep-learning track** — PyTorch neural networks (MLP, ResNet-MLP,
  FT-Transformer) with median imputation + missingness indicators, trained
  from scratch and compared under the identical protocol.

Both tracks share the same stratified splits, physics feature engineering,
and evaluation: weighted metrics plus the Approximate Median Significance
(AMS) threshold selected on validation data. See
[`docs/model_card.md`](docs/model_card.md) for the full model details,
per-model tables, jet-multiplicity breakdown, and limitations.

## Results at a glance (held-out test set, weighted)

| Track / best model | Log-loss (weighted) | AUC (weighted) | AMS at chosen threshold |
|---|---|---|---|
| LightGBM (rank 1 of top-5 trees) | 0.1815 | 0.931 | **1.628** |
| XGBoost (best tree by test log-loss) | 0.1798 | 0.931 | 1.624 |
| MLP (best deep model) | **0.1791** | **0.932** | 1.623 |
| ResNet-MLP | 0.1892 | 0.931 | 1.619 |
| FT-Transformer | 0.1881 | 0.931 | 1.585 |

All eight final models are statistically close; no track dominates. These
numbers describe simulated data only — not a discovery claim on real
collisions. Details and per-model hyperparameters are in the model card.

## Prerequisites

| Requirement | Linux | Windows | macOS |
|---|---|---|---|
| Python ≥ 3.10 | ✅ (developed and tested: 3.14) | Should work | Should work (CPU) |
| GPU acceleration (DL track) | NVIDIA (verified: Quadro P520, Pascal/sm_61) | NVIDIA, depending on wheel availability for your GPU + Python combination | ❌ No CUDA on macOS |
| Disk / RAM | ~2 GB for the DL venv; 8 GB RAM recommended | Same | Same |

The code is cross-platform (pathlib-based paths, no OS-specific calls) and is
expected to run on Windows and macOS on CPU; it has been tested on Linux.
GPU acceleration is only available on Linux/Windows with NVIDIA hardware.

### Install

Linux / macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Windows (PowerShell):

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

If the PowerShell execution policy blocks activation, invoke the interpreter
directly instead, e.g. `.\.venv\Scripts\python.exe -m programs.pipeline_scripts.run_pipeline`.

Deep-learning dependencies are optional. Install the default PyTorch wheel
for your platform and GPU:

```bash
pip install -e ".[dl]"
```

Then verify your exact combination with the environment check below; it runs
a real GPU smoke test before you commit to a long training run:

```bash
python -m programs.pipeline_scripts.check_dl_env
# exit 0: GPU-ready · exit 2: CPU-only usable (very slow for DL) · exit 1: torch broken/missing
```

> **macOS limitation:** there is no CUDA support on macOS, and the DL track
> currently targets CUDA or CPU (not MPS). On macOS the deep track therefore
> runs on CPU only and the full screening + training schedule can take days.
> macOS users are encouraged to run the classic track, which is fast on CPU,
> and treat the DL track as a small smoke test.

## Data

Source: ATLAS Higgs Boson Machine Learning Challenge, CERN Open Data Portal,
DOI [`10.7483/OPENDATA.ATLAS.ZBP2.M5T8`](https://doi.org/10.7483/OPENDATA.ATLAS.ZBP2.M5T8)
(also documented in `references/technical-documentation/`).

The dataset is **not** stored in this repository (it is gitignored; see
`.gitignore`). Download `compressed-atlas-higgs.csv.gz` from the source
above, place it at `references/raw-data/compressed-atlas-higgs.csv.gz`, and
verify its integrity:

```
SHA-256 (compressed): f370a6c17b2c8f552fb4620385cf8667f9943a5b1afb3f7c6ead84510d04a8dc
SHA-256 (extracted):  948bc6a393495d7f807627e6f2ddc358e325d2db8e03644d98011c7dc640d135
```

Then produce `references/raw-data/extracted-atlas-higgs.csv` — on Linux/macOS:

```bash
gzip -dk references/raw-data/compressed-atlas-higgs.csv.gz
```

or, identically on every OS (including Windows), with Python:

```bash
python -c "import gzip,shutil; shutil.copyfileobj(gzip.open('references/raw-data/compressed-atlas-higgs.csv.gz','rb'), open('references/raw-data/extracted-atlas-higgs.csv','wb'))"
```

The training/validation/test CSVs are regenerated deterministically by the
`split` stage (seed 37); do not edit them by hand.

## Running the pipelines

All commands below assume the virtual environment is active and are identical
on Linux, Windows, and macOS.

Classic (tree) track:

```bash
python -m programs.pipeline_scripts.run_pipeline --stage validate  # data checks -> artifacts/validation_reports/
python -m programs.pipeline_scripts.run_pipeline --stage split     # stratified splits -> references/processed-data/
python -m programs.pipeline_scripts.run_pipeline --stage train     # randomized search -> top-5 pipelines (artifacts/model_artifacts/)
python -m programs.pipeline_scripts.run_pipeline --stage eval      # weighted metrics + plots for the top-5
# python -m programs.pipeline_scripts.run_pipeline                # all stages (default)
```

Deep-learning track (optional; run `check_dl_env` first):

```bash
python -m programs.pipeline_scripts.run_dl --stage train   # screening + refits -> artifacts/deep_learning/
python -m programs.pipeline_scripts.run_dl --stage eval    # calibration + weighted metrics + plots
# python -m programs.pipeline_scripts.run_dl               # all stages (default)
```

Notes:

- `--stage eval` requires the corresponding `--stage train` artifacts.
- Every run logs to the console and to `artifacts/logs/pipeline.log`.
- Tree training took ≈1 h 40 min and DL training ≈7 h 15 min on the
  development machine (12-core CPU; DL on a Quadro P520 GPU). On CPU alone,
  the DL schedule takes days — prefer the classic track there.
- Tests: `python -m pytest tests -q` (fast, synthetic data only).

## Project structure

```
.
├── config/config.yaml                  # single source of truth (paths, data columns, models, DL, logging)
├── docs/model_card.md                  # model card: methods, tables, limitations
├── programs/
│   ├── utils/                          # config loading, logging setup
│   ├── main_scripts/                   # validate, split, clean, build, preprocess, train, evaluate
│   │   └── deep_learning/              # preprocessing, models (MLP/ResNet/FT-Transformer), training, evaluation
│   ├── pipeline_scripts/               # run_pipeline (trees), run_dl (deep), check_dl_env
│   └── notebook/eda.ipynb              # exploratory data analysis (narrative, executed)
├── references/
│   ├── raw-data/                       # dataset (downloaded, gitignored)
│   ├── processed-data/                 # generated splits (gitignored CSVs)
│   └── technical-documentation/        # ATLAS/HiggsML challenge paper (PDF)
├── artifacts/                          # generated outputs (gitignored): reports, models, plots, logs
└── tests/                              # behavior tests for the stages and DL submodule
```

## Method in brief

- **Sentinel handling.** `-999` marks structurally absent jet kinematics
  (missing exactly when the jet count cannot provide them; 70.9% of events
  for subleading-jet quantities). Cleaning converts it to NaN in exactly the
  configured sentinel columns. Tree boosters keep NaN natively; networks use
  median imputation plus missingness indicators. Rows and high-missingness
  columns are never dropped.
- **Splits.** Stratified by label (60/20/20, seed 37), `EventId`-disjoint and
  asserted. `PRI_jet_num` is a feature, never a grouping key.
- **Leakage safeguards.** `EventId`, `Weight`, `KaggleWeight`, and
  `KaggleSet` never enter the feature matrix (weights are for evaluation
  only). Stateless cleaning/featurization is identical per split; everything
  fitted (imputers, scalers, models) lives inside per-model pipelines fitted
  on train. Test data are used once per track, after all decisions are frozen.
- **Tree track.** Randomized search per family on train (3-fold CV,
  log-loss), refit of the top-5 on the full training set; only those five
  pipelines are persisted.
- **Deep track.** Shared features (45) → DL preprocessing (60 inputs with
  indicators) → MLP / ResNet-MLP / FT-Transformer trained from scratch with
  AdamW, cosine schedule, and early stopping on validation log-loss. Best
  variant per architecture is refit on full train; a validation-fit
  temperature calibrates probabilities.
- **Evaluation.** Thresholds maximise weighted AMS on validation
  (`b_reg = 10`). Headline metrics are weighted by the physics `Weight`;
  unweighted metrics are reported alongside for comparability.

## Outputs

Generated artifacts (all gitignored and reproducible by rerunning the stages):

| Location | Contents |
|---|---|
| `artifacts/validation_reports/` | Raw-data validation report (JSON) |
| `artifacts/model_artifacts/` | Top-5 tree pipelines (`.joblib`), `model_metadata.json`, `metrics.json`, `plots/` |
| `artifacts/deep_learning/` | Per-architecture `best_state.pt` + configs + histories, `screening_summary.json`, `metrics.json`, `dl_metrics.json`, `plots/` |
| `artifacts/logs/pipeline.log` | Run log |

## Limitations

- Simulated challenge data only; no real-data discovery claim is made.
- `DER_mass_MMC` missingness (15.2%) cannot be proven MAR or MNAR from
  observed data; it is handled by retaining NaN/indicators rather than
  assuming a mechanism.
- Deep-learning GPU support depends on the installed PyTorch wheel matching
  your GPU architecture (verify with `check_dl_env`); on CPU alone the full
  schedule is impractically slow, and macOS has no CUDA path (CPU only, no
  MPS yet).
- No HTTP serving/deployment is included; the deliverables are the training
  pipelines, their artifacts, and this documentation.

## License

Code and documentation in this repository are released under the MIT License
(see [`LICENSE`](LICENSE)). The ATLAS dataset itself remains subject to its
source terms at CERN Open Data; obtain it from the DOI above rather than from
this repository.
