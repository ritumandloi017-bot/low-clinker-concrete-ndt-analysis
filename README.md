# Low-Clinker Binary and Ternary SCM Concrete: Experimental Dataset and Group-Validated
NDT Analysis (`v1.2.0`)
Reproducible experimental dataset and ordinary least squares (OLS) cross-validation
pipeline evaluating compressive strength, split tensile strength, and rebound hammer
index behavior across binary and ternary supplementary cementitious material (SCM)
concrete mixes.
## Repository Structure
```text
low-clinker-concrete-ndt-analysis/
├── data/
│ └── MTech_Thesis_Concrete_Master_Dataset.csv
├── figures/
│ └── thesis_python_analysis.png
├── src/
│ └── analyze_scm_ndt_models.py
├── LICENSE
├── README.md
└── requirements.txt
```
## Installation & Execution
```bash
pip install -r requirements.txt
python src/analyze_scm_ndt_models.py
```
Running `src/analyze_scm_ndt_models.py` validates the dataset schema, prints subgroup
associations and 5-fold `GroupKFold` cross-validation metrics, and regenerates
`figures/thesis_python_analysis.png`.
## Dataset Screening & Measurement Units
* **Master dataset:** `data/MTech_Thesis_Concrete_Master_Dataset.csv` (`366` raw records
across `183` unique `Mix_ID` designs at 21-day and 28-day curing ages).
* **Rebound hammer screening:** Rebound hammer readings are treated as a dimensionless
surface-hardness index rather than direct `MPa` values. Seven implausible readings
(`Rebound_Hammer_Value < 10`, flagged in `Data_Notes`) are screened to `NaN` while
retaining valid mechanical test measurements, leaving `359` complete modeling records
across `183` `Mix_ID` groups (`180` records across `180` `Mix_ID` groups in the 28-dayonly subset).
* **Target-unit evaluation:** All regression models predict strength directly in `MPa`,
and all error metrics (`CV R²`, `RMSE`, `MAE`) are computed in `MPa`—no raw rebound-index
values are subtracted from `MPa` measurements.
## Validation Methodology & Model Specifications
* **Leak-free group splitting:** Models are evaluated via 5-fold `GroupKFold` grouped by
`Mix_ID` so paired 21-day and 28-day observations from the same concrete mix never appear
in both training and validation sets within a fold. Categorical SCM indicators
(`SCM_1_Type`, `SCM_2_Type`) are one-hot encoded inside each training fold via a scikitlearn `Pipeline` and `ColumnTransformer`.
* **Out-of-fold vs. full-sample reference model:** All reported cross-validation metrics
(`CV R²`, `RMSE`, `MAE`) are calculated strictly from out-of-fold (`oof_preds`)
predictions on held-out `Mix_ID` groups. A separate full-sample fit is retained solely as
a reference model for coefficient inspection, not cross-validation scoring.
