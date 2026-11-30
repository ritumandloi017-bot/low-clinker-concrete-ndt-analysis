
# Low-Clinker Binary and Ternary SCM Concrete: Experimental Dataset and Group-Validated NDT Analysis

**Current development:** `v1.2.1` (in progress on `main`)  
**Previous published release:** `v1.2.0`

A reproducible Python workflow for exploratory analysis and group-aware statistical modelling of experimental binary and ternary supplementary cementitious material (SCM) concrete data. The project evaluates compressive strength, split tensile strength, and rebound hammer index relationships.

## Repository Structure

```text
low-clinker-concrete-ndt-analysis/
├── data/
│   └── MTech_Thesis_Concrete_Master_Dataset.csv
├── figures/
│   └── thesis_python_analysis.png
├── src/
│   └── analyze_scm_ndt_models.py
├── LICENSE
├── README.md
└── requirements.txt
```

## Installation and Execution

Requirements: Python 3.10 or later.

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the analysis from the repository root:

```bash
python src/analyze_scm_ndt_models.py
```

The script checks for required dataset columns, screens implausible rebound hammer readings, performs five-fold group cross-validation, reports model evaluation metrics, and regenerates the diagnostic figure.

## Dataset Description and Screening

The master dataset contains 366 experimental records representing 183 unique concrete mixture designs (`Mix_ID`), with observations at 21 and 28 days of curing.

Recorded variables include:

- Mixture identification and type (binary or ternary).
- Water-to-binder ratio and OPC/SCM proportions.
- SCM types and replacement percentages.
- Curing age and slump.
- Compressive strength (MPa).
- Split tensile strength (MPa).
- Rebound hammer index.
- Data notes.

### Rebound Hammer Screening

Rebound hammer readings below 10 are treated as implausible and replaced with missing values for modelling. The original mechanical strength measurements are retained.

The current dataset is expected to yield 359 records after rebound hammer screening. The 28-day subset is expected to contain 180 records. These counts must be verified against the exact dataset and model-specific filtering rules used for each release.

Rebound hammer readings are dimensionless index values. They are not strength measurements in MPa.

## Validation Methodology

Five-fold `GroupKFold` cross-validation is used, with `Mix_ID` as the grouping variable.

This prevents observations belonging to the same concrete mixture from appearing in both training and validation sets within a fold. It is particularly important because each mixture has measurements at multiple curing ages.

Categorical SCM variables (`SCM_1_Type` and `SCM_2_Type`) are one-hot encoded using `OneHotEncoder` inside a scikit-learn `Pipeline` and `ColumnTransformer`. Consequently, categorical preprocessing is fitted separately within each training fold.

All reported cross-validation metrics are calculated from out-of-fold predictions for held-out groups.

### Model Data Filtering

Model-specific datasets should include only observations with valid values for the variables required by each model.

- M1 and M3 require valid screened rebound hammer readings because they use rebound hammer as a predictor.
- M4 does not use rebound hammer readings. Its dataset should therefore be filtered using its own required target, predictor, grouping, and mixture variables, rather than excluding observations solely because their rebound hammer readings are missing.

The separate M4 filtering correction is planned for `v1.2.1` and will be verified against the updated analysis script before release.

## Model Specification

### M1 — Rebound Hammer Calibration

**Target:** Compressive strength (MPa).

**Predictor:** Screened rebound hammer index only.

Purpose: To evaluate the predictive relationship between rebound hammer readings and measured compressive strength.

### M3 — Combined Strength and Mixture Model

**Target:** Compressive strength (MPa).

**Predictors:** Rebound hammer index, split tensile strength, SCM type indicators, and available numerical mixture and experimental variables.

Purpose: To evaluate compressive strength prediction using combined non-destructive, mechanical-property, and mixture information.

This is not a rebound-hammer-only model. Split tensile strength is obtained through a destructive mechanical test.

### M4 — Split Tensile Strength Model

**Target:** Split tensile strength (MPa).

**Predictors:** Measured compressive strength, SCM type indicators, and available numerical mixture and experimental variables.

Purpose: To examine the relationship between compressive and split tensile strength in the experimental dataset.

Its predictive performance must not be interpreted as evidence of standalone non-destructive split tensile strength prediction.

## Evaluation Metrics

The models are evaluated using:

- **R²:** Coefficient of determination calculated from out-of-fold predictions.
- **RMSE:** Root mean squared prediction error, expressed in MPa.
- **MAE:** Mean absolute prediction error, expressed in MPa.

Metrics are calculated against measured strength values in MPa. Rebound hammer index values are never directly subtracted from strength measurements.

Verified numerical results (`R²`, `RMSE`, `MAE`, and model-specific sample counts) will be reported after reproducing the analysis from the final tagged release. No unverified performance values are reported in this development version.

## Limitations

- The analysis is based on a specific experimental dataset and should not be assumed to represent all concrete mixtures or construction conditions.
- The models are exploratory statistical models, not universal design equations.
- Rebound hammer readings are influenced by surface and testing conditions.
- M3 requires split tensile strength measurements and therefore is not a standalone non-destructive prediction workflow.
- M4 uses measured compressive strength as a predictor and is not an independent NDT model.
- Cross-validation performance does not establish external validity. Independent experimental datasets are needed for broader validation.
- The results must not be used directly for structural certification or safety-critical engineering decisions.

## Reproducibility

For reproducible results, use the tagged release and its corresponding dataset and source files.

Record the following when reproducing a release:

- Python version.
- Installed dependency versions.
- Dataset record counts.
- Number of unique mixture groups.
- Model-specific sample counts.
- Cross-validation metrics.

The diagnostic figure is regenerated at:

`figures/thesis_python_analysis.png`

Numerical results will be added only after they have been reproduced and verified against the corresponding tagged release.

## Licensing

- **Source code (`src/`):** MIT License. See `LICENSE`.
- **Experimental dataset (`data/`):** Creative Commons Attribution 4.0 International (CC BY 4.0).
- **Documentation:** Creative Commons Attribution 4.0 International (CC BY 4.0).

The dataset and documentation licence and attribution information should be checked before reuse.

## Author

Ritu Tomar

Civil and Structural Engineering  
Research interests: Sustainable concrete, supplementary cementitious materials, concrete durability, and non-destructive testing.
