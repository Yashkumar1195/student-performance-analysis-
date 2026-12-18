"""Self-contained NumPy/Pandas preprocessing and ML regression models."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

NUMERIC_FEATURES = [
    "study_hours_per_week",
    "attendance_rate",
    "previous_gpa",
    "assignment_completion_rate",
    "sleep_hours",
    "tutoring_sessions",
    "extracurricular_hours",
    "stress_level",
]
ORDINAL_FEATURES = ["parental_education"]
ORDINAL_ORDER = ["High School", "Associate", "Bachelor", "Master", "PhD"]
NOMINAL_FEATURES = ["gender", "internet_access", "learning_style"]
ALL_FEATURES = NUMERIC_FEATURES + ORDINAL_FEATURES + NOMINAL_FEATURES


class TabularPreprocessor:
    """Leakage-free preprocessor: median imputation + missing flags, ordinal, one-hot, and z-score scaling."""

    def __init__(self) -> None:
        self.num_medians: dict[str, float] = {}
        self.num_means: np.ndarray | None = None
        self.num_stds: np.ndarray | None = None
        self.cat_modes: dict[str, str] = {}
        self.nominal_categories: dict[str, list[str]] = {}
        self.feature_names_: list[str] = []

    def fit(self, df: pd.DataFrame) -> "TabularPreprocessor":
        for col in NUMERIC_FEATURES:
            self.num_medians[col] = float(df[col].median())

        for col in ORDINAL_FEATURES + NOMINAL_FEATURES:
            mode_series = df[col].dropna().mode()
            self.cat_modes[col] = str(mode_series.iloc[0]) if len(mode_series) > 0 else "Unknown"

        for col in NOMINAL_FEATURES:
            cats = sorted(df[col].fillna(self.cat_modes[col]).astype(str).unique().tolist())
            self.nominal_categories[col] = cats

        num_mat = self._build_numeric_matrix(df, fit_mode=True)
        self.num_means = num_mat.mean(axis=0)
        stds = num_mat.std(axis=0)
        self.num_stds = np.where(stds < 1e-8, 1.0, stds)

        self.feature_names_ = (
            list(NUMERIC_FEATURES)
            + [f"{c}_missing" for c in NUMERIC_FEATURES]
            + ["parental_education_ord"]
            + [f"{c}={cat}" for c in NOMINAL_FEATURES for cat in self.nominal_categories[c]]
        )
        return self

    def _build_numeric_matrix(self, df: pd.DataFrame, fit_mode: bool = False) -> np.ndarray:
        cols = []
        miss_flags = []
        for col in NUMERIC_FEATURES:
            s = pd.to_numeric(df[col], errors="coerce")
            miss_flags.append(s.isna().to_numpy(dtype=float))
            cols.append(s.fillna(self.num_medians[col]).to_numpy(dtype=float))

        ord_vals = (
            df["parental_education"]
            .fillna(self.cat_modes["parental_education"])
            .astype(str)
            .map({name: float(idx) for idx, name in enumerate(ORDINAL_ORDER)})
            .fillna(-1.0)
            .to_numpy(dtype=float)
        )
        return np.column_stack(cols + miss_flags + [ord_vals])

    def transform(self, df: pd.DataFrame) -> np.ndarray:
        assert self.num_means is not None and self.num_stds is not None
        num_mat = self._build_numeric_matrix(df)
        num_scaled = (num_mat - self.num_means) / self.num_stds

        nom_cols = []
        for col in NOMINAL_FEATURES:
            series = df[col].fillna(self.cat_modes[col]).astype(str).to_numpy()
            for cat in self.nominal_categories[col]:
                nom_cols.append((series == cat).astype(float))

        return np.column_stack([num_scaled] + nom_cols)

    def fit_transform(self, df: pd.DataFrame) -> np.ndarray:
        return self.fit(df).transform(df)


class MeanBaselineRegressor:
    """Naive baseline predicting the training target mean."""

    def __init__(self) -> None:
        self.mean_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "MeanBaselineRegressor":
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), self.mean_, dtype=float)


class LinearRegressionNP:
    """Ordinary Least Squares linear regression via SVD least squares."""

    def __init__(self) -> None:
        self.weights_: np.ndarray | None = None
        self.bias_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearRegressionNP":
        X_aug = np.column_stack([np.ones(len(X)), X])
        coef, *_ = np.linalg.lstsq(X_aug, y, rcond=None)
        self.bias_ = float(coef[0])
        self.weights_ = coef[1:]
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.weights_ is not None
        return X @ self.weights_ + self.bias_


class RidgeRegressionNP:
    """L2-regularized linear regression solved in closed form."""

    def __init__(self, alpha: float = 5.0) -> None:
        self.alpha = alpha
        self.weights_: np.ndarray | None = None
        self.bias_: float = 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RidgeRegressionNP":
        x_mean = X.mean(axis=0)
        y_mean = float(y.mean())
        Xc = X - x_mean
        yc = y - y_mean
        n_features = X.shape[1]
        gram = Xc.T @ Xc + self.alpha * np.eye(n_features)
        self.weights_ = np.linalg.solve(gram, Xc.T @ yc)
        self.bias_ = float(y_mean - x_mean @ self.weights_)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        assert self.weights_ is not None
        return X @ self.weights_ + self.bias_


@dataclass
class _TreeNode:
    value: float
    feature_idx: int | None = None
    threshold: float | None = None
    left: "_TreeNode | None" = None
    right: "_TreeNode | None" = None


class DecisionTreeRegressorNP:
    """CART regression tree using vectorized variance reduction splitting."""

    def __init__(
        self,
        max_depth: int = 5,
        min_samples_leaf: int = 5,
        max_features: int | None = None,
        seed: int = 42,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.seed = seed
        self.root_: _TreeNode | None = None
        self._rng = np.random.default_rng(seed)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DecisionTreeRegressorNP":
        self._rng = np.random.default_rng(self.seed)
        self.root_ = self._build(X, y, depth=0)
        return self

    def _best_split(self, X: np.ndarray, y: np.ndarray) -> tuple[int | None, float | None]:
        n_samples, n_features = X.shape
        if n_samples < 2 * self.min_samples_leaf:
            return None, None

        feat_indices = np.arange(n_features)
        if self.max_features is not None and self.max_features < n_features:
            feat_indices = self._rng.choice(feat_indices, size=self.max_features, replace=False)

        total_sum = float(y.sum())
        total_sq = float(np.dot(y, y))
        parent_sse = total_sq - (total_sum * total_sum) / n_samples

        best_gain = 1e-9
        best_feat: int | None = None
        best_thresh: float | None = None

        for j in feat_indices:
            col = X[:, j]
            order = np.argsort(col, kind="mergesort")
            x_sorted = col[order]
            y_sorted = y[order]

            # Valid split indices where feature value strictly increases
            diff_mask = x_sorted[:-1] != x_sorted[1:]
            if not np.any(diff_mask):
                continue

            left_count = np.arange(1, n_samples)
            right_count = n_samples - left_count
            valid = diff_mask & (left_count >= self.min_samples_leaf) & (right_count >= self.min_samples_leaf)
            if not np.any(valid):
                continue

            left_sum = np.cumsum(y_sorted)[:-1]
            right_sum = total_sum - left_sum
            left_sq = np.cumsum(y_sorted * y_sorted)[:-1]
            right_sq = total_sq - left_sq

            sse = (left_sq - (left_sum * left_sum) / left_count) + (
                right_sq - (right_sum * right_sum) / right_count
            )
            gain = np.where(valid, parent_sse - sse, -1.0)
            idx = int(np.argmax(gain))
            if gain[idx] > best_gain:
                best_gain = float(gain[idx])
                best_feat = int(j)
                best_thresh = float(0.5 * (x_sorted[idx] + x_sorted[idx + 1]))

        return best_feat, best_thresh

    def _build(self, X: np.ndarray, y: np.ndarray, depth: int) -> _TreeNode:
        node_val = float(np.mean(y))
        if depth >= self.max_depth or len(y) < 2 * self.min_samples_leaf or np.std(y) < 1e-7:
            return _TreeNode(value=node_val)

        feat, thresh = self._best_split(X, y)
        if feat is None or thresh is None:
            return _TreeNode(value=node_val)

        left_mask = X[:, feat] <= thresh
        right_mask = ~left_mask
        return _TreeNode(
            value=node_val,
            feature_idx=feat,
            threshold=thresh,
            left=self._build(X[left_mask], y[left_mask], depth + 1),
            right=self._build(X[right_mask], y[right_mask], depth + 1),
        )

    def _predict_row(self, row: np.ndarray) -> float:
        node = self.root_
        while node is not None and node.feature_idx is not None and node.threshold is not None:
            node = node.left if row[node.feature_idx] <= node.threshold else node.right
        return node.value if node is not None else 0.0

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.array([self._predict_row(row) for row in X], dtype=float)


class RandomForestRegressorNP:
    """Bagged ensemble of CART regression trees with feature subsampling."""

    def __init__(
        self,
        n_estimators: int = 45,
        max_depth: int = 8,
        min_samples_leaf: int = 4,
        seed: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.seed = seed
        self.trees_: list[DecisionTreeRegressorNP] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForestRegressorNP":
        rng = np.random.default_rng(self.seed)
        n_samples, n_features = X.shape
        max_feat = max(1, int(np.sqrt(n_features) * 1.5))
        self.trees_ = []
        for i in range(self.n_estimators):
            idx = rng.integers(0, n_samples, size=n_samples)
            tree = DecisionTreeRegressorNP(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                max_features=max_feat,
                seed=self.seed + i,
            )
            tree.fit(X[idx], y[idx])
            self.trees_.append(tree)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        preds = np.mean([t.predict(X) for t in self.trees_], axis=0)
        return preds


class GradientBoostingRegressorNP:
    """Stage-wise gradient boosted regression trees optimizing squared error."""

    def __init__(
        self,
        n_estimators: int = 75,
        learning_rate: float = 0.08,
        max_depth: int = 3,
        min_samples_leaf: int = 6,
        seed: int = 42,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.seed = seed
        self.init_pred_: float = 0.0
        self.trees_: list[DecisionTreeRegressorNP] = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GradientBoostingRegressorNP":
        self.init_pred_ = float(np.mean(y))
        pred = np.full(len(y), self.init_pred_, dtype=float)
        self.trees_ = []
        for i in range(self.n_estimators):
            residuals = y - pred
            tree = DecisionTreeRegressorNP(
                max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                seed=self.seed + i,
            )
            tree.fit(X, residuals)
            pred = pred + self.learning_rate * tree.predict(X)
            self.trees_.append(tree)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        pred = np.full(len(X), self.init_pred_, dtype=float)
        for tree in self.trees_:
            pred = pred + self.learning_rate * tree.predict(X)
        return pred


@dataclass
class StudentPerformancePipeline:
    """End-to-end preprocessing + regressor wrapper compatible with DataFrame inputs."""

    preprocessor: TabularPreprocessor = field(default_factory=TabularPreprocessor)
    estimator: Any = None

    def fit(self, X_df: pd.DataFrame, y: pd.Series | np.ndarray) -> "StudentPerformancePipeline":
        X_proc = self.preprocessor.fit_transform(X_df)
        self.estimator.fit(X_proc, np.asarray(y, dtype=float))
        return self

    def predict(self, X_df: pd.DataFrame) -> np.ndarray:
        X_proc = self.preprocessor.transform(X_df)
        return self.estimator.predict(X_proc)
