"""Train and evaluate ML models for Student Performance Analysis & Prediction."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import joblib
import numpy as np
import pandas as pd

from ml_models import (
    ALL_FEATURES,
    NOMINAL_FEATURES,
    NUMERIC_FEATURES,
    ORDINAL_FEATURES,
    GradientBoostingRegressorNP,
    LinearRegressionNP,
    MeanBaselineRegressor,
    RandomForestRegressorNP,
    RidgeRegressionNP,
    StudentPerformancePipeline,
    TabularPreprocessor,
)

TARGET_COL = "final_exam_score"


def rmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.sqrt(np.mean((y_true - y_pred) ** 2)))


def mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true - y_pred)))


def r2_score_np(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    return 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0


def score_to_tier(score: float) -> str:
    """Map numeric exam score to performance tier."""
    if score < 50:
        return "At Risk"
    if score < 65:
        return "Average"
    if score < 80:
        return "Good"
    return "Excellent"


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_boot: int = 500,
    seed: int = 42,
) -> dict[str, list[float]]:
    """Compute 95% bootstrap confidence intervals for RMSE, MAE, and R2."""
    rng = np.random.default_rng(seed)
    n = len(y_true)
    rmses, maes, r2s = [], [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yt = y_true[idx]
        yp = y_pred[idx]
        rmses.append(rmse(yt, yp))
        maes.append(mae(yt, yp))
        r2s.append(r2_score_np(yt, yp))
    return {
        "rmse_ci_95": [float(np.percentile(rmses, 2.5)), float(np.percentile(rmses, 97.5))],
        "mae_ci_95": [float(np.percentile(maes, 2.5)), float(np.percentile(maes, 97.5))],
        "r2_ci_95": [float(np.percentile(r2s, 2.5)), float(np.percentile(r2s, 97.5))],
    }


def kfold_cross_validate(
    make_estimator: Callable[[], Any],
    X_df: pd.DataFrame,
    y: np.ndarray,
    n_splits: int = 5,
    seed: int = 42,
) -> dict[str, float]:
    """Run deterministic K-fold cross-validation fitting preprocessor strictly per fold."""
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(X_df))
    folds = np.array_split(indices, n_splits)

    fold_rmses, fold_maes, fold_r2s = [], [], []
    for i in range(n_splits):
        val_idx = folds[i]
        train_idx = np.concatenate([folds[j] for j in range(n_splits) if j != i])
        pipe = StudentPerformancePipeline(
            preprocessor=TabularPreprocessor(),
            estimator=make_estimator(),
        )
        pipe.fit(X_df.iloc[train_idx], y[train_idx])
        preds = pipe.predict(X_df.iloc[val_idx])
        yt = y[val_idx]
        fold_rmses.append(rmse(yt, preds))
        fold_maes.append(mae(yt, preds))
        fold_r2s.append(r2_score_np(yt, preds))

    return {
        "cv_rmse_mean": round(float(np.mean(fold_rmses)), 3),
        "cv_mae_mean": round(float(np.mean(fold_maes)), 3),
        "cv_r2_mean": round(float(np.mean(fold_r2s)), 4),
    }


def compute_permutation_importance(
    pipeline: StudentPerformancePipeline,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    n_repeats: int = 12,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Measure test RMSE increase when each input column is randomly permuted."""
    rng = np.random.default_rng(seed)
    base_rmse = rmse(y_test, pipeline.predict(X_test))
    rows = []
    for col in ALL_FEATURES:
        deltas = []
        for _ in range(n_repeats):
            X_perm = X_test.copy()
            X_perm[col] = rng.permutation(X_perm[col].to_numpy())
            perm_rmse = rmse(y_test, pipeline.predict(X_perm))
            deltas.append(perm_rmse - base_rmse)
        rows.append(
            {
                "feature": col,
                "importance_mean": round(float(np.mean(deltas)), 4),
                "importance_std": round(float(np.std(deltas)), 4),
            }
        )
    return sorted(rows, key=lambda x: x["importance_mean"], reverse=True)


def train_and_evaluate(dataset_path: Path, artifacts_dir: Path) -> dict[str, Any]:
    """Run full training, cross-validation, slice error analysis, and export best model."""
    df = pd.read_csv(dataset_path)
    df = df.dropna(subset=[TARGET_COL]).drop_duplicates(subset=["student_id"]).reset_index(drop=True)

    X = df[ALL_FEATURES].reset_index(drop=True)
    y = df[TARGET_COL].to_numpy(dtype=float)

    # Strict featurization ordering: split BEFORE fitting any preprocessing pipeline
    rng = np.random.default_rng(42)
    perm_idx = rng.permutation(len(df))
    test_size = int(round(0.20 * len(df)))
    test_idx = perm_idx[:test_size]
    train_idx = perm_idx[test_size:]

    X_train, X_test = X.iloc[train_idx].reset_index(drop=True), X.iloc[test_idx].reset_index(drop=True)
    y_train, y_test = y[train_idx], y[test_idx]

    candidate_factories: dict[str, Callable[[], Any]] = {
        "Naive Baseline (Mean)": MeanBaselineRegressor,
        "Linear Regression": LinearRegressionNP,
        "Ridge Regression": lambda: RidgeRegressionNP(alpha=5.0),
        "Random Forest": lambda: RandomForestRegressorNP(n_estimators=45, max_depth=8, min_samples_leaf=4, seed=42),
        "Gradient Boosting": lambda: GradientBoostingRegressorNP(
            n_estimators=75, learning_rate=0.08, max_depth=3, min_samples_leaf=6, seed=42
        ),
    }

    results: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, StudentPerformancePipeline] = {}

    for name, factory in candidate_factories.items():
        cv_stats = kfold_cross_validate(factory, X_train, y_train, n_splits=5, seed=42)
        pipe = StudentPerformancePipeline(
            preprocessor=TabularPreprocessor(),
            estimator=factory(),
        )
        pipe.fit(X_train, y_train)

        y_pred_train = pipe.predict(X_train)
        y_pred_test = pipe.predict(X_test)

        test_rmse = rmse(y_test, y_pred_test)
        test_mae = mae(y_test, y_pred_test)
        test_r2 = r2_score_np(y_test, y_pred_test)
        train_r2 = r2_score_np(y_train, y_pred_train)
        ci = bootstrap_ci(y_test, y_pred_test)

        results.append(
            {
                "model": name,
                **cv_stats,
                "train_r2": round(train_r2, 4),
                "test_rmse": round(test_rmse, 3),
                "test_mae": round(test_mae, 3),
                "test_r2": round(test_r2, 4),
                "rmse_ci_95": [round(v, 3) for v in ci["rmse_ci_95"]],
                "mae_ci_95": [round(v, 3) for v in ci["mae_ci_95"]],
                "r2_ci_95": [round(v, 4) for v in ci["r2_ci_95"]],
            }
        )
        fitted_pipelines[name] = pipe

    results_sorted = sorted(results, key=lambda r: r["test_rmse"])
    best_model_name = results_sorted[0]["model"]
    best_pipeline = fitted_pipelines[best_model_name]

    feature_importance = compute_permutation_importance(best_pipeline, X_test, y_test)

    # Slice-based error analysis on held-out test set
    test_eval_df = X_test.copy()
    test_eval_df["actual_score"] = y_test
    test_eval_df["predicted_score"] = np.clip(best_pipeline.predict(X_test), 0, 100).round(2)
    test_eval_df["residual"] = (test_eval_df["actual_score"] - test_eval_df["predicted_score"]).round(2)

    slice_metrics: dict[str, list[dict[str, Any]]] = {}
    for slice_col in ["internet_access", "gender", "parental_education"]:
        groups = []
        slice_series = test_eval_df[slice_col].astype("object").fillna("Missing")
        for val, grp in test_eval_df.groupby(slice_series):
            yt_g = grp["actual_score"].to_numpy()
            yp_g = grp["predicted_score"].to_numpy()
            groups.append(
                {
                    "group": str(val),
                    "count": int(len(grp)),
                    "mae": round(mae(yt_g, yp_g), 3),
                    "rmse": round(rmse(yt_g, yp_g), 3),
                }
            )
        slice_metrics[slice_col] = groups

    missing_summary = {col: int(cnt) for col, cnt in df.isna().sum().items() if cnt > 0}

    artifacts_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, artifacts_dir / "best_student_model.joblib")
    test_eval_df.to_csv(artifacts_dir / "test_predictions.csv", index=False)

    report = {
        "dataset_rows": int(len(df)),
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "missing_values_before_imputation": missing_summary,
        "best_model": best_model_name,
        "model_comparison": results_sorted,
        "feature_importance": feature_importance,
        "slice_error_analysis": slice_metrics,
    }
    (artifacts_dir / "evaluation_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent
    summary = train_and_evaluate(
        base_dir / "student_performance_dataset.csv",
        base_dir / "models",
    )
    print(f"Best model: {summary['best_model']}")
    for row in summary["model_comparison"]:
        print(
            f"  {row['model']:22s} | CV RMSE: {row['cv_rmse_mean']:.3f} | "
            f"Test RMSE: {row['test_rmse']:.3f} | Test MAE: {row['test_mae']:.3f} | Test R2: {row['test_r2']:.4f}"
        )
