# Low-Clinker Concrete Strength & Rebound Hammer Analysis

Reproducible Python (`pandas`, `numpy`, `scipy`, `matplotlib`) workflow analyzing a structured dataset of 183 concrete mixtures (366 paired records at 21 and 28 days of curing) across binary and ternary supplementary cementitious material (SCM) blends and water–binder ($w/b$) ratios of 0.30, 0.40, and 0.50.

## Repository Structure
- `data/MTech_Thesis_Concrete_Master_Dataset.csv`: Structured dataset with mixture proportions, curing age, slump, compressive strength, split tensile strength, rebound hammer readings, and `Data_Notes`.
- `src/analyze_scm_ndt_models.py`: Data screening, group comparisons, and 5-fold cross-validated ordinary least-squares (OLS) regression models.
- `figures/thesis_python_analysis.png`: Four-panel diagnostic figure comparing 28-day strength trends, rebound hammer vs. compressive strength behavior, and cross-validated predictions.

## Key Summary Results ($N = 359$ complete records after outlier screening)
- **28-day compressive strength:** Binary mixes averaged 31.83–32.27 MPa across $w/b = 0.30\text{–}0.50$, compared with 27.03–28.74 MPa for ternary mixes.
- **28-day split tensile strength:** Ternary mixes averaged 5.93–7.04 MPa across $w/b = 0.30\text{–}0.50$, compared with 4.07–4.78 MPa for binary mixes.
- **5-fold cross-validation:**
  - Rebound hammer alone predicting compressive strength: $R^2 = -0.010$, $\text{RMSE} = 4.38\text{ MPa}$, $\text{MAE} = 3.56\text{ MPa}$
  - Full mixture, age, binder, and split tensile model predicting compressive strength: $R^2 = 0.687$, $\text{RMSE} = 2.44\text{ MPa}$, $\text{MAE} = 1.53\text{ MPa}$
  - Binder and compressive strength model predicting split tensile strength: $R^2 = 0.869$, $\text{RMSE} = 0.54\text{ MPa}$, $\text{MAE} = 0.43\text{ MPa}$
