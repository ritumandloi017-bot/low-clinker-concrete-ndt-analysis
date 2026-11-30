# Low-Clinker Binary and Ternary SCM Concrete: Experimental Dataset and Group-Validated NDT Analysis

**Current development:** `v1.2.1` (in progress on `main`)  
**Previous published release:** `v1.2.0`

A reproducible Python workflow for exploratory analysis and group-aware statistical modelling of experimental binary and ternary supplementary cementitious material (SCM) concrete data.

The project evaluates relationships between compressive strength, split tensile strength, rebound hammer index, and concrete mixture characteristics.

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

The analysis also generates the following files when the script is executed:

- `model_evaluation_results.csv` — numerical model evaluation results, saved in the repository root.
- `figures/thesis_python_analysis.png` — diagnostic scatter plots.

The generated results CSV is not necessarily included in the repository until it is uploaded and committed.

## Installation and Execution

**Requirements:** Python 3.10 or later.

Clone or download the repository and open a terminal in its root directory.

### Create and activate a virtual environment (Windows)

```bash
py -m venv .venv
.venv\Scripts\activate
```

### Install dependencies

```bash
python -m pip install -r requirements.txt
```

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
- **M3 – 28-day:** Uses the M3 dataset restricted to observations with a curing
