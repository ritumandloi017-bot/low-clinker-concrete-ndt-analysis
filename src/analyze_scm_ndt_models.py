
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "MTech_Thesis_Concrete_Master_Dataset.csv"
FIGURE_PATH = ROOT / "figures" / "thesis_python_analysis.png"
RESULTS_PATH = ROOT / "model_evaluation_results.csv"

# Analysis-only screening rule. It does not establish that a raw reading is
# experimentally invalid; the original Rebound_Hammer_Value is never changed.
REBOUND_SCREENING_THRESHOLD = 10.0


def validate_dataset(df: pd.DataFrame) -> None:
    """Validate dataset structure without changing experimental observations.

    Scientific ranges that conflict with the thesis (for example, slump and
    rebound readings) are deliberately not used as rejection criteria here.
    """
    required_cols = [
        "Mix_ID",
        "Mix_Type",
        "WB_Ratio",
        "OPC_pct",
        "SCM_1_Type",
        "SCM_1_pct",
        "SCM_2_Type",
        "SCM_2_pct",
        "Total_SCM_pct",
        "Curing_Age_Days",
        "Slump_mm",
        "Compressive_Strength_MPa",
        "Split_Tensile_Strength_MPa",
        "Rebound_Hammer_Value",
        "Data_Notes",
    ]

    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    if df.empty:
        raise ValueError("Dataset contains no records.")

    if df["Mix_ID"].isna().any() or df["Mix_ID"].astype(str).str.strip().eq("").any():
        raise ValueError("Mix_ID contains missing or blank values.")

    if df["Mix_Type"].isna().any():
        raise ValueError("Mix_Type contains missing values.")

    allowed_mix_types = {"Binary", "Ternary"}
    observed_mix_types = set(df["Mix_Type"].astype(str).unique())
    unexpected_mix_types = observed_mix_types - allowed_mix_types
    if unexpected_mix_types:
        raise ValueError(
            f"Unexpected Mix_Type values: {sorted(unexpected_mix_types)}"
        )

    numeric_cols = [
        "WB_Ratio",
        "OPC_pct",
        "SCM_1_pct",
        "SCM_2_pct",
        "Total_SCM_pct",
        "Curing_Age_Days",
        "Slump_mm",
        "Compressive_Strength_MPa",
        "Split_Tensile_Strength_MPa",
        "Rebound_Hammer_Value",
    ]
    for col in numeric_cols:
        converted = pd.to_numeric(df[col], errors="coerce")
        if converted.isna().any():
            raise ValueError(f"{col} contains missing or non-numeric values.")
        if not np.isfinite(converted.to_numpy(dtype=float)).all():
            raise ValueError(f"{col} contains non-finite values.")

    if (df["WB_Ratio"] < 0.30).any() or (df["WB_Ratio"] > 0.50).any():
        raise ValueError("WB_Ratio contains values outside the thesis's 0.30–0.50 range.")

    if not df["Curing_Age_Days"].isin([21, 28]).all():
        raise ValueError("Curing_Age_Days contains values other than 21 or 28.")

    if df.duplicated(subset=["Mix_ID", "Curing_Age_Days"]).any():
        duplicates = df.loc[
            df.duplicated(subset=["Mix_ID", "Curing_Age_Days"], keep=False),
            ["Mix_ID", "Curing_Age_Days"],
        ]
        raise ValueError(
            "Duplicate Mix_ID/curing-age records found: "
            f"{duplicates.to_dict(orient='records')[:10]}"
        )

    ages_per_mix = df.groupby("Mix_ID")["Curing_Age_Days"].agg(list)
    invalid_age_pairs = ages_per_mix[
        ages_per_mix.apply(lambda ages: sorted(ages) != [21, 28])
    ]
    if not invalid_age_pairs.empty:
        raise ValueError(
            "Each Mix_ID must have exactly one 21-day and one 28-day record. "
            f"Problem mixes: {invalid_age_pairs.index.tolist()[:10]}"
        )

    mix_design_cols = [
        "Mix_Type",
        "WB_Ratio",
        "OPC_pct",
        "SCM_1_Type",
        "SCM_1_pct",
        "SCM_2_Type",
        "SCM_2_pct",
        "Total_SCM_pct",
    ]
    inconsistent_design = (
        df.groupby("Mix_ID")[mix_design_cols]
        .nunique(dropna=False)
        .gt(1)
        .any(axis=1)
    )
    if inconsistent_design.any():
        raise ValueError(
            "Mix-design fields differ between curing-age records for Mix_ID(s): "
            f"{inconsistent_design[inconsistent_design].index.tolist()[:10]}"
        )

    percentages = df[
        ["OPC_pct", "SCM_1_pct", "SCM_2_pct", "Total_SCM_pct"]
    ]
    if ((percentages < 0) | (percentages > 100)).any().any():
        raise ValueError("SCM/OPC percentages must be between 0 and 100.")

    if not np.allclose(
        df["OPC_pct"] + df["Total_SCM_pct"],
        100.0,
        atol=0.01,
        rtol=0.0,
    ):
        raise ValueError("OPC_pct + Total_SCM_pct does not equal 100% for every record.")

    if not np.allclose(
        df["SCM_1_pct"] + df["SCM_2_pct"],
        df["Total_SCM_pct"],
        atol=0.01,
        rtol=0.0,
    ):
        raise ValueError(
            "SCM_1_pct + SCM_2_pct does not equal Total_SCM_pct for every record."
        )

    no_scm = {"none", "nan", ""}
    scm1_type = df["SCM_1_Type"].astype(str).str.strip().str.lower()
    scm2_type = df["SCM_2_Type"].astype(str).str.strip().str.lower()
    binary = df["Mix_Type"].eq("Binary")
    ternary = df["Mix_Type"].eq("Ternary")

    if (
        scm1_type.isin(no_scm).any()
        or df["SCM_1_pct"].le(0).any()
    ):
        raise ValueError("Every record must identify a positive first SCM.")

    if (
        scm2_type.loc[ternary].isin(no_scm).any()
        or df.loc[ternary, "SCM_2_pct"].le(0).any()
    ):
        raise ValueError(
            "Ternary records must identify a positive second SCM."
        )

    binary_scm2_type = df.loc[binary, "SCM_2_Type"]
    binary_scm2_type_text = (
        binary_scm2_type.astype("string").str.strip().str.casefold()
    )
    binary_has_no_second_type = (
        binary_scm2_type.isna()
        | binary_scm2_type_text.eq("none").fillna(False)
    ).all()

    if (
        not binary_has_no_second_type
        or not np.isclose(
            df.loc[binary, "SCM_2_pct"].to_numpy(dtype=float),
            0.0,
            atol=0.01,
            rtol=0.0,
        ).all()
    ):
        raise ValueError(
            "Binary records must contain exactly one SCM; the second SCM "
            "must be absent and its percentage must be zero."
        )

    if (
        scm1_type.loc[ternary].to_numpy()
        == scm2_type.loc[ternary].to_numpy()
    ).any():
        raise ValueError("Ternary records must use two distinct SCM types.")

    if df["Mix_ID"].nunique() < 2:
        raise ValueError("At least two unique Mix_ID groups are required.")


def evaluate_group_cv(
    df: pd.DataFrame,
    feature_cols: list[str],
    cat_cols: list[str],
    target_col: str,
    n_splits: int = 5,
) -> dict[str, object]:

    if df.empty:
        raise ValueError(
            f"No records available for model predicting {target_col}."
        )

    if df["Mix_ID"].nunique() < 2:
        raise ValueError(
            f"At least two unique Mix_ID groups are required for {target_col}."
        )

    n_groups = df["Mix_ID"].nunique()
    splits = min(n_splits, n_groups)

    gkf = GroupKFold(n_splits=splits)

    X = df[feature_cols].copy()
    y = df[target_col].to_numpy(dtype=float)
    groups = df["Mix_ID"].to_numpy()

    oof_preds = np.full(
        shape=len(df),
        fill_value=np.nan,
        dtype=float,
    )

    num_cols = [c for c in feature_cols if c not in cat_cols]

    transformers = []

    if num_cols:
        transformers.append(
            ("num", "passthrough", num_cols)
        )

    if cat_cols:
        transformers.append(
            (
                "cat",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                cat_cols,
            )
        )

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
    )

    validation_counts = np.zeros(len(df), dtype=int)

    for train_idx, val_idx in gkf.split(X, y, groups=groups):

        train_groups = set(groups[train_idx])
        validation_groups = set(groups[val_idx])
        overlap = train_groups.intersection(validation_groups)
        if overlap:
            raise RuntimeError(
                "Group leakage detected: Mix_ID values occur in both "
                f"training and validation folds: {sorted(overlap)[:10]}"
            )

        validation_counts[val_idx] += 1

        model = Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("regressor", LinearRegression()),
            ]
        )

        model.fit(
            X.iloc[train_idx],
            y[train_idx],
        )

        oof_preds[val_idx] = model.predict(
            X.iloc[val_idx]
        )

    if not np.all(validation_counts == 1):
        raise RuntimeError(
            "GroupKFold did not assign every row to exactly one "
            "out-of-fold validation set."
        )

    if not np.isfinite(oof_preds).all():
        raise RuntimeError(
            "Out-of-fold predictions contain missing or non-finite values."
        )

    rmse = float(
        np.sqrt(
            mean_squared_error(y, oof_preds)
        )
    )

    mae = float(
        mean_absolute_error(y, oof_preds)
    )

    cv_r2 = float(
        r2_score(y, oof_preds)
    )

    return {
        "n": int(len(df)),
        "groups": int(n_groups),
        "cv_r2": cv_r2,
        "rmse": rmse,
        "mae": mae,
        "y_true": y,
        "oof_preds": oof_preds,
    }


def main() -> None:

    raw_df = pd.read_csv(DATA_PATH)

    validate_dataset(raw_df)

    df = raw_df.copy()

    # Apply the documented analysis-only screening rule.
    # Values below the threshold remain intact in Rebound_Hammer_Value.
    df["Rebound_Hammer_Clean"] = df[
        "Rebound_Hammer_Value"
    ].where(
        df["Rebound_Hammer_Value"] >= REBOUND_SCREENING_THRESHOLD,
        np.nan,
    )
    screened_count = int(df["Rebound_Hammer_Clean"].isna().sum())
    print(
        "Rebound screening: "
        f"{screened_count} of {len(df)} records below "
        f"{REBOUND_SCREENING_THRESHOLD:g} were excluded from models using "
        "the cleaned rebound feature; raw readings are preserved."
    )

    # Treat missing SCM categories as no SCM entry.
    df["SCM_1_Type"] = (
        df["SCM_1_Type"]
        .fillna("None")
        .astype(str)
    )

    df["SCM_2_Type"] = (
        df["SCM_2_Type"]
        .fillna("None")
        .astype(str)
    )

    # Identify numerical context variables. This includes curing age,
    # mixture proportions and measured slump; it is not design-only input.
    numeric_candidates = [
        c
        for c in df.select_dtypes(include=[np.number]).columns
        if c not in {
            "Compressive_Strength_MPa",
            "Split_Tensile_Strength_MPa",
            "Rebound_Hammer_Value",
        }
    ]

    numeric_context_cols = [
        c
        for c in numeric_candidates
        if c != "Rebound_Hammer_Clean"
    ]

    # M1: Rebound hammer only.
    m1_df = df.dropna(
        subset=[
            "Rebound_Hammer_Clean",
            "Compressive_Strength_MPa",
        ]
    ).copy()

    # M3: Combined model.
    m3_df = df.dropna(
        subset=[
            "Rebound_Hammer_Clean",
            "Compressive_Strength_MPa",
            "Split_Tensile_Strength_MPa",
        ]
    ).copy()

    # M4: Split tensile strength model.
    m4_df = df.dropna(
        subset=[
            "Compressive_Strength_MPa",
            "Split_Tensile_Strength_MPa",
        ]
    ).copy()

    # M1: Rebound hammer only -> compressive strength.
    m1_res = evaluate_group_cv(
        m1_df,
        feature_cols=[
            "Rebound_Hammer_Clean",
        ],
        cat_cols=[],
        target_col="Compressive_Strength_MPa",
    )

    # M3: Rebound hammer + split tensile strength
    # + SCM categories + mix-design variables.
    m3_res = evaluate_group_cv(
        m3_df,
        feature_cols=[
            "Rebound_Hammer_Clean",
            "Split_Tensile_Strength_MPa",
            "SCM_1_Type",
            "SCM_2_Type",
        ] + numeric_context_cols,
        cat_cols=[
            "SCM_1_Type",
            "SCM_2_Type",
        ],
        target_col="Compressive_Strength_MPa",
    )

    # M4: Compressive strength + SCM categories
    # + mix-design variables -> split tensile strength.
    m4_res = evaluate_group_cv(
        m4_df,
        feature_cols=[
            "Compressive_Strength_MPa",
            "SCM_1_Type",
            "SCM_2_Type",
        ] + numeric_context_cols,
        cat_cols=[
            "SCM_1_Type",
            "SCM_2_Type",
        ],
        target_col="Split_Tensile_Strength_MPa",
    )

    # M3 restricted to 28-day curing records.
    df_28 = m3_df[
        m3_df["Curing_Age_Days"] == 28
    ].copy()

    m3_28_res = evaluate_group_cv(
        df_28,
        feature_cols=[
            "Rebound_Hammer_Clean",
            "Split_Tensile_Strength_MPa",
            "SCM_1_Type",
            "SCM_2_Type",
        ] + numeric_context_cols,
        cat_cols=[
            "SCM_1_Type",
            "SCM_2_Type",
        ],
        target_col="Compressive_Strength_MPa",
    )

    # Display dataset counts.
    print(f"Raw records: {len(raw_df)}")

    print(
        f"M1 records: {len(m1_df)} "
        f"across {m1_df['Mix_ID'].nunique()} mixes"
    )

    print(
        f"M3 records: {len(m3_df)} "
        f"across {m3_df['Mix_ID'].nunique()} mixes"
    )

    print(
        f"M3 28-day records: {len(df_28)} "
        f"across {df_28['Mix_ID'].nunique()} mixes"
    )

    print(
        f"M4 records: {len(m4_df)} "
        f"across {m4_df['Mix_ID'].nunique()} mixes"
    )

    # Collect model evaluation results.
    results = [
        ("M1 - Rebound hammer only", m1_res),
        ("M3 - Combined model", m3_res),
        ("M3 - 28-day only", m3_28_res),
        ("M4 - Split tensile model", m4_res),
    ]

    results_rows = []

    print("\nModel evaluation results:")

    for label, res in results:

        print(
            f"{label}: "
            f"n={res['n']} "
            f"({res['groups']} mixes) | "
            f"CV R2={res['cv_r2']:.3f} | "
            f"RMSE={res['rmse']:.3f} MPa | "
            f"MAE={res['mae']:.3f} MPa"
        )

        results_rows.append(
            {
                "Model": label,
                "Records": res["n"],
                "Unique_Mixes": res["groups"],
                "Group_CV_R2": res["cv_r2"],
                "RMSE_MPa": res["rmse"],
                "MAE_MPa": res["mae"],
            }
        )

    results_df = pd.DataFrame(results_rows)

    results_df.to_csv(
        RESULTS_PATH,
        index=False,
    )

    print(
        f"\nModel evaluation results saved to: {RESULTS_PATH}"
    )

    # Generate four-panel diagnostic figure.
    FIGURE_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df_28_plot = df[
        df["Curing_Age_Days"] == 28
    ].dropna(
        subset=[
            "WB_Ratio",
            "Compressive_Strength_MPa",
            "Split_Tensile_Strength_MPa",
        ]
    ).copy()

    comp_by_wb = (
        df_28_plot
        .groupby("WB_Ratio")["Compressive_Strength_MPa"]
        .mean()
        .sort_index()
    )

    tensile_by_wb = (
        df_28_plot
        .groupby("WB_Ratio")["Split_Tensile_Strength_MPa"]
        .mean()
        .sort_index()
    )

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 9),
    )

    # Panel 1: 28-day mean compressive strength by w/b ratio.
    axes[0, 0].bar(
        comp_by_wb.index.astype(str),
        comp_by_wb.values,
    )

    axes[0, 0].set_title(
        "28-Day Mean Compressive Strength by w/b Ratio"
    )
    axes[0, 0].set_xlabel("Water-to-Binder Ratio")
    axes[0, 0].set_ylabel("Mean Compressive Strength (MPa)")

    # Panel 2: 28-day mean split tensile strength by w/b ratio.
    axes[0, 1].bar(
        tensile_by_wb.index.astype(str),
        tensile_by_wb.values,
    )

    axes[0, 1].set_title(
        "28-Day Mean Split Tensile Strength by w/b Ratio"
    )
    axes[0, 1].set_xlabel("Water-to-Binder Ratio")
    axes[0, 1].set_ylabel("Mean Split Tensile Strength (MPa)")

    # Panel 3: Rebound hammer versus compressive strength.
    axes[1, 0].scatter(
        m1_df["Rebound_Hammer_Clean"],
        m1_df["Compressive_Strength_MPa"],
        alpha=0.65,
        edgecolor="none",
    )

    axes[1, 0].set_title(
        "Compressive Strength (MPa) vs. Rebound Hammer Index"
    )
    axes[1, 0].set_xlabel("Screened Rebound Hammer Index")
    axes[1, 0].set_ylabel("Compressive Strength (MPa)")

    # Panel 4: Actual versus out-of-fold predicted M3 strength.
    axes[1, 1].scatter(
        m3_res["y_true"],
        m3_res["oof_preds"],
        alpha=0.65,
        edgecolor="none",
    )

    lower = min(
        np.min(m3_res["y_true"]),
        np.min(m3_res["oof_preds"]),
    )
    upper = max(
        np.max(m3_res["y_true"]),
        np.max(m3_res["oof_preds"]),
    )

    axes[1, 1].plot(
        [lower, upper],
        [lower, upper],
        linestyle="--",
    )

    axes[1, 1].set_title(
        f"Model 3 (GroupKFold CV): R2 = {m3_res['cv_r2']:.3f}, "
        f"RMSE = {m3_res['rmse']:.2f} MPa"
    )
    axes[1, 1].set_xlabel("Actual Compressive Strength (MPa)")
    axes[1, 1].set_ylabel("Predicted Compressive Strength (MPa)")

    fig.tight_layout()

    fig.savefig(
        FIGURE_PATH,
        dpi=200,
    )

    plt.close(fig)

    print(
        f"Figure saved to: {FIGURE_PATH}"
    )


if __name__ == "__main__":
    main()
