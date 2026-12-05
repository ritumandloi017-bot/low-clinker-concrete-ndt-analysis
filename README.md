# Low-Clinker Binary and Ternary SCM Concrete: Experimental Dataset and Group-Validated NDT Analysis

**Latest published release:** `v1.2.1` (1 December 2026)  
**Current development:** post-release audit updates on `main`; these changes are not yet part of a new published release.

A reproducible Python workflow for exploratory analysis and group-aware statistical modelling of experimental binary and ternary supplementary cementitious material (SCM) concrete data.

The project evaluates relationships between compressive strength, split tensile strength, rebound hammer index, and concrete mixture characteristics.

## Repository Structure

```text
low-clinker-concrete-ndt-analysis/
├── data/
│   └── MTech_Thesis_Concrete_Master_Dataset.csv
├── figures/
│   ├── Gemini_Generated_Image_fzu8gzfzu8gzfzu8.png
│   └── thesis_python_analysis.png
├── src/
│   └── analyze_scm_ndt_models.py
├── environment-lock.txt
├── LICENSE
├── model_evaluation_results.csv
├── README.md
└── requirements.txt
```

The repository contains the experimental dataset, analysis script, diagnostic figures, model evaluation results, and dependency specifications.

The analysis script can regenerate the following outputs when executed:

- `model_evaluation_results.csv` — numerical model evaluation results, saved in the repository root.
- `figures/thesis_python_analysis.png` — a four-panel diagnostic figure containing two bar charts (28-day mean strengths by water-to-binder ratio) and two scatter plots (rebound hammer versus compressive strength; actual versus out-of-fold predicted compressive strength).

The `environment-lock.txt` file records the pinned package versions used for the development analysis. The `requirements.txt` file provides flexible minimum dependency versions and may install newer packages, so it is not intended to reproduce the exact recorded environment.

## Installation and Execution

**Recorded analysis environment:** Python 3.15.2 with the package versions listed in `environment-lock.txt`. Other Python/package combinations have not yet been independently verified to reproduce identical metrics.

Clone or download the repository and open a terminal in its root directory.

### Create and activate a virtual environment (Windows)

```bash
py -3.15 -m venv .venv
.venv\Scripts\activate
```

### Install the recorded package versions

For the closest reproduction of the recorded analysis environment, install the pinned versions:

```bash
python -m pip install -r environment-lock.txt
```

For a flexible installation with minimum dependency versions instead, use:

```bash
python -m pip install -r requirements.txt
```

The flexible installation may resolve to different package versions and produce slightly different numerical results.

### Run the analysis

```bash
python -u src/analyze_scm_ndt_models.py
```

The script:

1. Validates required dataset columns and mixture identifiers.
2. Screens implausibly low rebound hammer readings.
3. Creates model-specific datasets for M1, M3 and M4.
4. Performs group cross-validation using `Mix_ID`.
5. Calculates pooled out-of-fold prediction metrics.
6. Saves numerical evaluation results.
7. Generates diagnostic figures.
## Dataset Description and Screening

The master dataset contains **366 experimental records** representing **183 unique concrete mixture designs** (`Mix_ID`), with observations at 21 and 28 days of curing.

Recorded variables include:

- Mixture identification and type (binary or ternary).
- Water-to-binder ratio.
- OPC and SCM proportions.
- SCM types and replacement percentages.
- Curing age and slump.
- Compressive strength (MPa).
- Split tensile strength (MPa).
- Rebound hammer index.
- Data notes.

### Rebound Hammer Screening

Rebound hammer readings below 10 are treated as implausible and replaced with missing values in the cleaned modelling variable.

The original dataset values are not overwritten.

This screening results in 359 records with valid rebound hammer readings out of 366 original records.

Rebound hammer readings are dimensionless index values and are not strength measurements in MPa.

### Model-Specific Data Filtering

Separate datasets are constructed according to the variables required by each model:

- **M1:** Requires valid rebound hammer readings and compressive strength.
- **M3:** Requires valid rebound hammer readings, compressive strength and split tensile strength.
- **M4:** Requires compressive strength and split tensile strength. Rebound hammer readings are not required because they are not used as predictors.
- **M3 – 28-day:** Uses the M3 dataset restricted to observations with a curing age of 28 days.

This model-specific filtering avoids unnecessarily excluding observations from models that do not use rebound hammer readings.

## Thesis-to-Dataset Traceability and Unresolved Differences

The CSV is a published analysis dataset, but it should not be described as a fully verified transcription of every experimental programme detail in the thesis. The following documentary differences remain unresolved:

- **Binary mix designs:** The thesis describes six binary SCM groups, including Alccofine-only mixes, with material-specific replacement schedules. The CSV contains five binary categories and does not contain an Alccofine-only binary category; its recorded replacement levels do not match all the schedules stated in the thesis.
- **Ternary mix designs:** The thesis describes four fly-ash-based combinations (fly ash with Alccofine, silica fume, metakaolin or marble powder). The CSV records five Alccofine-based combinations, including combinations with rice husk ash, and therefore does not match the thesis's four stated groups.
- **Slump:** The thesis describes a 60–90 mm target range. In the CSV, 120 of the 183 unique mix designs have recorded slump values outside that range. These values are retained; being outside a stated target does not by itself prove that a measurement is erroneous.
- **Specimen and replicate traceability:** The thesis contains internally inconsistent specimen totals. The CSV has 366 age-specific records for 183 mix IDs, but it does not provide individual specimen IDs or the underlying replicate readings needed to verify the stated averaging procedure.
- **Strength and rebound readings:** The CSV values cannot be independently reconciled with original laboratory records as part of this release audit. The thesis is used as the documentary comparison source; no separate original laboratory workbook was available for verification.

These differences must not be silently corrected by changing experimental values or by treating the CSV as proof of the thesis's original laboratory records. The Python workflow validates dataset structure and performs statistical analysis; it does not resolve experimental provenance or establish which conflicting documentary account is correct. Independent laboratory records are required to settle those questions.

## Validation Methodology

Five-fold `GroupKFold` cross-validation is used, with `Mix_ID` as the grouping variable.

This prevents observations belonging to the same concrete mixture from appearing in both training and validation sets within a fold.

Grouping is particularly relevant because individual mixture designs have measurements at multiple curing ages.

Categorical SCM variables (`SCM_1_Type` and `SCM_2_Type`) are one-hot encoded using `OneHotEncoder` inside a scikit-learn `Pipeline` and `ColumnTransformer`.

Categorical encoding is fitted separately within each training fold.

All reported cross-validation metrics are calculated from pooled out-of-fold predictions for held-out groups.

## Model Specification

### M1 — Rebound Hammer Only

**Target:** Compressive strength (MPa).

**Predictor:**

- Screened rebound hammer index.

**Purpose:** To evaluate the predictive relationship between rebound hammer readings and measured compressive strength.

### M3 — Combined Strength and Mixture Model

**Target:** Compressive strength (MPa).

**Predictors:**

- Screened rebound hammer index.
- Measured split tensile strength.
- SCM type indicators.
- Numerical context variables: curing age, water-to-binder ratio, OPC percentage, SCM percentages, total SCM percentage and measured slump.

**Purpose:** To examine compressive-strength estimation using combined rebound, destructive mechanical-test and mixture/experimental information.

This is not a rebound-hammer-only model. Split tensile strength is obtained through a destructive mechanical test, and measured slump is also an input. The result must not be presented as a standalone NDT prediction.

### M3 — 28-Day Subset

This is the M3 model evaluated using only observations with a curing age of 28 days.

The predictor and target definitions remain the same as the full M3 model.

### M4 — Split Tensile Strength Model

**Target:** Split tensile strength (MPa).

**Predictors:**

- Measured compressive strength.
- SCM type indicators.
- Numerical context variables: curing age, water-to-binder ratio, OPC percentage, SCM percentages, total SCM percentage and measured slump.

**Purpose:** To examine the relationship between measured compressive and split tensile strength using mixture and experimental context.

M4 does not use rebound hammer readings as a predictor. It uses measured compressive strength and measured slump; its performance must not be interpreted as evidence of standalone non-destructive split tensile strength prediction.

## Model Evaluation Results

The following results were reproduced locally on 30 November 2026 using the development analysis script and the corresponding experimental dataset.

| **Model**                | **Records (n)** | **Mix groups** | **CV R²** | **RMSE (MPa)** | **MAE (MPa)** |
| ------------------------ | --------------- | -------------- | --------- | -------------- | ------------- |
| M1 – Rebound hammer only | 359             | 183            | 0.015     | 3.252          | 2.609         |
| M3 – Combined model      | 359             | 183            | 0.548     | 2.204          | 1.697         |
| M3 – 28-day only         | 180             | 180            | 0.309     | 2.286          | 1.758         |
| M4 – Split tensile model | 366             | 183            | 0.967     | 0.363          | 0.281         |

## Interpretation of Results

**M1:** The low R² indicates that rebound hammer index alone has limited predictive performance for compressive strength in this dataset.

**M3:** The combined model shows improved predictive performance, but it uses measured split tensile strength as an input. It should not be described as a standalone NDT model.

**M3 – 28-day:** Performance differs from the full M3 dataset, indicating that results should be interpreted in the context of curing age and available observations.

**M4:** The high R² reflects the relationship between measured compressive strength, mixture characteristics and split tensile strength in this dataset. It does not establish independent or standalone NDT prediction capability.

These results represent group-aware cross-validation within the experimental dataset. They do not constitute external validation on an independent dataset.

## Generated Outputs

Running the analysis script generates:

- `model_evaluation_results.csv` — model evaluation metrics.
- `figures/thesis_python_analysis.png` — a four-panel diagnostic figure with two bar charts and two scatter plots.

The generated files can be reproduced from the supplied dataset, analysis script and listed dependencies.

## Limitations

- The analysis is based on one experimental dataset and its specific mixture designs.
- Cross-validation performance does not establish generalisation to unrelated concrete mixtures or other laboratories.
- M1 evaluates rebound hammer index as the sole predictor; its performance should not be generalised beyond this dataset.
- M3 uses destructive split tensile strength as an input and is therefore not a standalone NDT prediction model.
- M4 uses measured compressive strength as an input and is not a standalone NDT prediction model.
- The SCM percentage variables (`SCM_1_pct`, `SCM_2_pct` and `Total_SCM_pct`) are mathematically related. Including them simultaneously may introduce multicollinearity and affect model interpretation. Therefore, individual predictor effects should be interpreted with caution.
- Further validation using independent datasets and experimental programmes is necessary.
- The reported results should be interpreted within the scope of the available experimental observations and selected predictors.

## Reproducibility

The analysis was executed locally on 30 November 2026 using Python 3.15.2, the development version of the analysis script and the corresponding experimental dataset.

The reported metrics are development-stage results for v1.2.1; they are not results from the previously published v1.2.0 release.

The script uses fixed analysis procedures and group-aware cross-validation to support reproducibility.

The exact package versions used for the analysis are documented in `environment-lock.txt`. The generated evaluation metrics are provided in `model_evaluation_results.csv`.

## Citation

To cite the archived **v1.2.1** software release (published 1 December 2026):

> Mandloi (Tomar), R. (2026). *Reproducible SCM Concrete & NDT Analysis (v1.2.1)* [Software]. Zenodo. https://doi.org/10.5281/zenodo.24717883

- Version DOI: [10.5281/zenodo.24717883](https://doi.org/10.5281/zenodo.24717883)
- Concept DOI (all versions): [10.5281/zenodo.24672629](https://doi.org/10.5281/zenodo.24672629)

The DOI above identifies the published v1.2.1 archive; it does not identify the later, unpublished audit updates currently on the `main` branch.

## License

- **Source code:** MIT License, as specified in the repository's `LICENSE` file.
- **Dataset and documentation:** Separate licensing and redistribution terms have not yet been established in this repository. Please contact the author for clarification before redistributing the dataset.

## Author

**Ritu Mandloi (Tomar)**

Civil and Structural Engineer | Structural Engineering | Concrete Materials and NDT Analysis
