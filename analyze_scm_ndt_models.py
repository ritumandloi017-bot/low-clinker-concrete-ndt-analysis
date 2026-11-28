Python
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats


def eval_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1.0 - (ss_res / ss_tot)
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))
    mae = np.mean(np.abs(y_true - y_pred))
    return r2, rmse, mae


def fit_ols_cv(x_df, y_ser, n_splits=5, seed=42):
    x_mat = np.column_stack([np.ones(len(x_df)), x_df.values.astype(float)])
    y_vec = y_ser.values.astype(float)

    beta_full, _, _, _ = np.linalg.lstsq(x_mat, y_vec, rcond=None)
    is_r2, is_rmse, is_mae = eval_metrics(y_vec, x_mat @ beta_full)

    rng = np.random.default_rng(seed)
    idx = np.arange(len(y_vec))
    rng.shuffle(idx)
    folds = np.array_split(idx, n_splits)
    oof_preds = np.zeros_like(y_vec)

    for k in range(n_splits):
        val_idx = folds[k]
        tr_idx = np.concatenate([folds[j] for j in range(n_splits) if j != k])
        beta_k, _, _, _ = np.linalg.lstsq(x_mat[tr_idx], y_vec[tr_idx], rcond=None)
        oof_preds[val_idx] = x_mat[val_idx] @ beta_k

    cv_r2, cv_rmse, cv_mae = eval_metrics(y_vec, oof_preds)
    return {
        "n": len(y_vec),
        "is_r2": is_r2,
        "is_rmse": is_rmse,
        "is_mae": is_mae,
        "cv_r2": cv_r2,
        "cv_rmse": cv_rmse,
        "cv_mae": cv_mae,
        "oof_preds": oof_preds,
    }


def main():
    base_dir = Path(__file__).resolve().parent.parent
    data_path = base_dir / "data" / "MTech_Thesis_Concrete_Master_Dataset.csv"
    fig_dir = base_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(data_path)

    # Screen out implausible rebound hammer reading (<10) flagged in Data_Notes
    df_clean = df.copy()
    df_clean.loc[df_clean["Rebound_Hammer_Value"] < 10, "Rebound_Hammer_Value"] = np.nan

    print("28-Day Compressive & Split Tensile Strength by Mix Type and w/b Ratio:")
    d28 = df_clean[df_clean["Curing_Age_Days"] == 28]
    print(
        d28.groupby(["Mix_Type", "WB_Ratio"])[
            ["Compressive_Strength_MPa", "Split_Tensile_Strength_MPa"]
        ]
        .mean()
        .round(2)
    )

    valid_ndt = df_clean.dropna(
        subset=["Compressive_Strength_MPa", "Rebound_Hammer_Value"]
    ).copy()
    valid_ndt["Abs_Diff"] = (
        valid_ndt["Rebound_Hammer_Value"] - valid_ndt["Compressive_Strength_MPa"]
    ).abs()

    print("\nCTM vs. RHT Discrepancy by Mix Type and Curing Age:")
    for (mtype, age), g in valid_ndt.groupby(["Mix_Type", "Curing_Age_Days"]):
        r_val, _ = stats.pearsonr(g["Rebound_Hammer_Value"], g["Compressive_Strength_MPa"])
        rmse_val = np.sqrt(
            np.mean((g["Rebound_Hammer_Value"] - g["Compressive_Strength_MPa"]) ** 2)
        )
        print(
            f"  {mtype:7s} | {age}d | n={len(g):3d} | "
            f"MAE={g['Abs_Diff'].mean():.2f} | RMSE={rmse_val:.2f} | r={r_val:.3f}"
        )

    mod_df = df_clean.dropna(
        subset=[
            "Compressive_Strength_MPa",
            "Rebound_Hammer_Value",
            "Split_Tensile_Strength_MPa",
            "WB_Ratio",
            "Total_SCM_pct",
            "Curing_Age_Days",
        ]
    ).copy()
    mod_df["Is_Ternary"] = (mod_df["Mix_Type"] == "Ternary").astype(int)
    scm1_dum = pd.get_dummies(mod_df["SCM_1_Type"], prefix="SCM1", drop_first=True, dtype=float)
    scm2_dum = pd.get_dummies(mod_df["SCM_2_Type"], prefix="SCM2", drop_first=True, dtype=float)

    x1 = mod_df[["Rebound_Hammer_Value"]]
    x3 = pd.concat(
        [
            mod_df[
                [
                    "Rebound_Hammer_Value",
                    "Split_Tensile_Strength_MPa",
                    "WB_Ratio",
                    "OPC_pct",
                    "SCM_1_pct",
                    "SCM_2_pct",
                    "Total_SCM_pct",
                    "Curing_Age_Days",
                    "Is_Ternary",
                ]
            ],
            scm1_dum,
            scm2_dum,
        ],
        axis=1,
    )
    x4 = pd.concat(
        [
            mod_df[["Compressive_Strength_MPa", "WB_Ratio", "Total_SCM_pct", "Curing_Age_Days", "Is_Ternary"]],
            scm1_dum,
            scm2_dum,
        ],
        axis=1,
    )

    m1 = fit_ols_cv(x1, mod_df["Compressive_Strength_MPa"])
    m3 = fit_ols_cv(x3, mod_df["Compressive_Strength_MPa"])
    m4 = fit_ols_cv(x4, mod_df["Split_Tensile_Strength_MPa"])

    print("\n5-Fold Cross-Validation Summary:")
    for name, res in [("M1 (f_c ~ RHT)", m1), ("M3 (f_c ~ Full)", m3), ("M4 (f_sp ~ f_c + Mix)", m4)]:
        print(
            f"  {name:22s} | CV R2={res['cv_r2']:.3f} | "
            f"CV RMSE={res['cv_rmse']:.3f} | CV MAE={res['cv_mae']:.3f}"
        )

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    fig.patch.set_facecolor("white")

    piv_cs28 = (
        d28.dropna(subset=["Compressive_Strength_MPa"])
        .groupby(["WB_Ratio", "Mix_Type"])["Compressive_Strength_MPa"]
        .mean()
        .unstack()
    )
    piv_cs28.plot(kind="bar", ax=axes[0, 0], color=["#2b6cb0", "#2f855a"], edgecolor="black", linewidth=0.6)
    axes[0, 0].set_title("28-Day Mean Compressive Strength by w/b Ratio")
    axes[0, 0].set_xlabel("Water-Binder (w/b) Ratio")
    axes[0, 0].set_ylabel("Compressive Strength (MPa)")
    axes[0, 0].tick_params(axis="x", rotation=0)
    axes[0, 0].grid(axis="y", linestyle="--", alpha=0.4)

    piv_st28 = (
        d28.dropna(subset=["Split_Tensile_Strength_MPa"])
        .groupby(["WB_Ratio", "Mix_Type"])["Split_Tensile_Strength_MPa"]
        .mean()
        .unstack()
    )
    piv_st28.plot(kind="bar", ax=axes[0, 1], color=["#2b6cb0", "#2f855a"], edgecolor="black", linewidth=0.6)
    axes[0, 1].set_title("28-Day Mean Split Tensile Strength by w/b Ratio")
    axes[0, 1].set_xlabel("Water-Binder (w/b) Ratio")
    axes[0, 1].set_ylabel("Split Tensile Strength (MPa)")
    axes[0, 1].tick_params(axis="x", rotation=0)
    axes[0, 1].grid(axis="y", linestyle="--", alpha=0.4)

    for mtype, col, marker in [("Binary", "#2b6cb0", "o"), ("Ternary", "#2f855a", "^")]:
        sub = valid_ndt[valid_ndt["Mix_Type"] == mtype]
        axes[1, 0].scatter(
            sub["Rebound_Hammer_Value"],
            sub["Compressive_Strength_MPa"],
            c=col,
            marker=marker,
            alpha=0.75,
            label=mtype,
            edgecolors="white",
            linewidth=0.4,
        )
    axes[1, 0].set_title("CTM Compressive Strength vs. Rebound Hammer Value")
    axes[1, 0].set_xlabel("Rebound Hammer Value (Cleaned)")
    axes[1, 0].set_ylabel("Compressive Strength (MPa)")
    axes[1, 0].grid(True, linestyle="--", alpha=0.4)
    axes[1, 0].legend(title="Mix Type")

    y_act = mod_df["Compressive_Strength_MPa"].values
    y_cv = m3["oof_preds"]
    axes[1, 1].scatter(y_act, y_cv, c="#805ad5", alpha=0.75, edgecolors="white", linewidth=0.4)
    lims = [min(y_act.min(), y_cv.min()) - 1, max(y_act.max(), y_cv.max()) + 1]
    axes[1, 1].plot(lims, lims, "k--", linewidth=1.2, label="1:1 Ideal Line")
    axes[1, 1].set_xlim(lims)
    axes[1, 1].set_ylim(lims)
    axes[1, 1].set_title(f"Model 3 (5-Fold CV): R² = {m3['cv_r2']:.3f}, RMSE = {m3['cv_rmse']:.2f} MPa")
    axes[1, 1].set_xlabel("Measured Compressive Strength (MPa)")
    axes[1, 1].set_ylabel("CV Predicted Compressive Strength (MPa)")
    axes[1, 1].grid(True, linestyle="--", alpha=0.4)
    axes[1, 1].legend()

    plt.tight_layout()
    plt.savefig(fig_dir / "thesis_python_analysis.png", dpi=200)
    plt.close()


if __name__ == "__main__":
    main()
