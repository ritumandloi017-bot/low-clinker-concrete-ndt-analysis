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


DATA_PATH = Path("data/MTech_Thesis_Concrete_Master_Dataset.csv")
FIGURE_PATH = Path("figures/thesis_python_analysis.png")


def validate_dataset(df: pd.DataFrame) -> None:
    required_cols = [
        "Mix_ID",
        "Curing_Age_Days",
        "Compressive_Strength_MPa",
        "Split_Tensile_Strength_MPa",
        "Rebound_Hammer_Value",
        "SCM_1_Type",
        "SCM_2_Type",
    ]
    missing = [col for col in required_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def evaluate_group_cv(
    df: pd.DataFrame,
    feature_cols: list[str],
    cat_cols: list[str],
    target_col: str,
    n_splits: int = 5,
) -> dict[str, float]:
    n_groups = df["Mix_ID"].nunique()
    splits = min(n_splits, n_groups)
    gkf = GroupKFold(n_splits=splits)

    X = df[feature_cols].copy()
    y = df[target_col].to_numpy(dtype=float)
    groups = df["Mix_ID"].to_numpy()
    oof_preds = np.full(shape=len(df), fill_value=np.nan, dtype=float)

    num_cols = [c for c in feature_cols if c not in cat_cols]
    transformers = []
    if num_cols:
        transformers.append(("num", "passthrough", num_cols))
    if cat_cols:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols)
        )

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

    for train_idx, val_idx in gkf.split(X, y, groups=groups):
        model = Pipeline(
            steps=[
                ("preprocess", preprocessor),
                ("regressor", LinearRegression()),
            ]
        )
        model.fit(X.iloc[train_idx], y[train_idx])
        oof_preds[val_idx] = model.predict(X.iloc[val_idx])

    full_model = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("regressor", LinearRegression()),
        ]
    )
    full_model.fit(X, y)
    _ = full_model  # Retained as separate full-sample reference model, not used for CV scoring

    rmse = float(np.sqrt(mean_squared_error(y, oof_preds)))
    mae = float(mean_absolute_error(y, oof_preds))
    cv_r2 = float(r2_score(y, oof_preds))
    return {
        "n": int(len(df)),
        "groups": int(n_groups),
        "cv_r2": cv_r2,
        "rmse": rmse,
        "mae": mae,
    }


def main() -> None:
    raw_df = pd.read_csv(DATA_PATH)
    validate_dataset(raw_df)

    df = raw_df.copy()
    df["Rebound_Hammer_Clean"] = df["Rebound_Hammer_Value"].where(
        df["Rebound_Hammer_Value"] >= 10, np.nan
    )
    df["SCM_1_Type"] = df["SCM_1_Type"].fillna("None").astype(str)
    df["SCM_2_Type"] = df["SCM_2_Type"].fillna("None").astype(str)

    numeric_candidates = [
        c
        for c in df.select_dtypes(include=[np.number]).columns
        if c not in {"Compressive_Strength_MPa", "Split_Tensile_Strength_MPa", "Rebound_Hammer_Value"}
    ]
    mix_num_cols = [c for c in numeric_candidates if c != "Rebound_Hammer_Clean"]

    model_df = df.dropna(
        subset=[
            "Rebound_Hammer_Clean",
            "Compressive_Strength_MPa",
            "Split_Tensile_Strength_MPa",
        ]
    ).copy()

    m1_res = evaluate_group_cv(
        model_df,
        feature_cols=["Rebound_Hammer_Clean"],
        cat_cols=[],
        target_col="Compressive_Strength_MPa",
    )
    m3_res = evaluate_group_cv(
        model_df,
        feature_cols=["Rebound_Hammer_Clean", "Split_Tensile_Strength_MPa", "SCM_1_Type", "SCM_2_Type"] + mix_num_cols,
        cat_cols=["SCM_1_Type", "SCM_2_Type"],
        target_col="Compressive_Strength_MPa",
    )
    m4_res = evaluate_group_cv(
        model_df,
        feature_cols=["Compressive_Strength_MPa", "SCM_1_Type", "SCM_2_Type"] + mix_num_cols,
        cat_cols=["SCM_1_Type", "SCM_2_Type"],
        target_col="Split_Tensile_Strength_MPa",
    )

    df_28 = model_df[model_df["Curing_Age_Days"] == 28].copy()
    m3_28_res = evaluate_group_cv(
        df_28,
        feature_cols=["Rebound_Hammer_Clean", "Split_Tensile_Strength_MPa", "SCM_1_Type", "SCM_2_Type"] + mix_num_cols,
        cat_cols=["SCM_1_Type", "SCM_2_Type"],
        target_col="Compressive_Strength_MPa",
    )

    print(f"Raw records: {len(raw_df)} | Screened modeling records: {len(model_df)} across {model_df['Mix_ID'].nunique()} mixes")
    for label, res in [
        ("M1 - Calibrated RHT", m1_res),
        ("M3 - Combined model", m3_res),
        ("M4 - Split tensile", m4_res),
        ("M3 - 28-day only", m3_28_res),
    ]:
        print(
            f"{label}: n={res['n']} ({res['groups']} mixes) | "
            f"CV R2={res['cv_r2']:.3f} | RMSE={res['rmse']:.3f} MPa | MAE={res['mae']:.3f} MPa"
        )

    FIGURE_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].scatter(
        model_df["Rebound_Hammer_Clean"],
        model_df["Compressive_Strength_MPa"],
        alpha=0.65,
        edgecolor="none",
    )
    axes[0].set_title("Rebound Hammer Index vs. Compressive Strength")
    axes[0].set_xlabel("Screened Rebound Hammer Index")
    axes[0].set_ylabel("Compressive Strength (MPa)")

    axes[1].scatter(
        model_df["Compressive_Strength_MPa"],
        model_df["Split_Tensile_Strength_MPa"],
        alpha=0.65,
        edgecolor="none",
    )
    axes[1].set_title("Compressive vs. Split Tensile Strength")
    axes[1].set_xlabel("Compressive Strength (MPa)")
    axes[1].set_ylabel("Split Tensile Strength (MPa)")

    fig.tight_layout()
    fig.savefig(FIGURE_PATH, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
