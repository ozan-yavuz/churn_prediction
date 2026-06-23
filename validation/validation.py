import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score


def _build_folds_from_boundaries(data, fold_boundaries, day_col="DAY"):
    data = data.sort_values(day_col).reset_index(drop=True)
    folds = []

    for boundary in fold_boundaries:
        train_start_day = boundary["train_start_day"]
        train_end_day = boundary["train_end_day"]
        train_days = np.asarray(boundary["train_days"], dtype=int)
        val_start_day = boundary["val_start_day"]
        val_end_day = boundary["val_end_day"]
        embargo_days = boundary["embargo_days"]
        train_day_stride = boundary["train_day_stride"]

        train_fold = data[data[day_col].isin(train_days)].copy()

        val_fold = data[
            (data[day_col] >= val_start_day) &
            (data[day_col] <= val_end_day)
        ].copy()

        fold = {
            "train_start_day": train_start_day,
            "train_end_day": train_end_day,
            "embargo_days": embargo_days,
            "train_day_stride": train_day_stride,
            "embargo_start_day": train_end_day + 1,
            "embargo_end_day": val_start_day - 1,
            "val_start_day": val_start_day,
            "val_end_day": val_end_day,
            "train": train_fold,
            "val": val_fold,
            "train_days": train_days.tolist(),
        }

        folds.append(fold)

    return folds


def generate_recent_rolling_window_folds(
    config,
    day_col="DAY",
    val_window=30,
    n_recent_folds=7,
    train_window_days=30,
    embargo_days=28,
    train_day_stride=10,
):
    data = config.df_processed.copy()
    data = data.sort_values(day_col).reset_index(drop=True)
    days = np.sort(data[day_col].unique())

    total_needed_days = n_recent_folds * val_window
    recent_days = days[-total_needed_days:]
    fold_boundaries = []

    for idx in range(n_recent_folds):
        val_days = recent_days[idx * val_window:(idx + 1) * val_window]
        val_start_day = val_days[0]
        val_end_day = val_days[-1]
        train_end_day = val_start_day - embargo_days - 1
        train_end_idx = np.searchsorted(days, train_end_day, side="right") - 1
        train_day_indices = train_end_idx - np.arange(train_window_days) * train_day_stride
        train_days = np.sort(days[train_day_indices]).tolist()
        fold_boundaries.append(
            {
                "train_start_day": train_days[0],
                "train_end_day": train_days[-1],
                "train_days": train_days,
                "embargo_days": embargo_days,
                "train_day_stride": train_day_stride,
                "val_start_day": val_start_day,
                "val_end_day": val_end_day,
            }
        )

    return _build_folds_from_boundaries(data=data, fold_boundaries=fold_boundaries, day_col=day_col)


def _safe_predict_proba(model, X):
    return model.predict_proba(X)[:, 1]


def _default_fit_predict(model, X_train, y_train, X_val, y_val):
    model.fit(X_train, y_train)
    return _safe_predict_proba(model, X_val), None


def walk_forward_validate(
    model,
    folds,
    config,
    fit_predict_fn=_default_fit_predict,
):
    results = []
    features = config.input_features
    target_col = config.target_col

    for fold in folds:
        train_fold = fold["train"]
        val_fold = fold["val"]

        X_train = train_fold[features]
        y_train = train_fold[target_col].values
        X_val = val_fold[features]
        y_val = val_fold[target_col].values

        p_naive = float(y_train.mean())
        pred_naive = np.full_like(y_val, p_naive, dtype=float)

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message=r"Bins whose width are too small \(i\.e\., <= 1e-8\) in feature .* are removed\..*",
                category=UserWarning,
                module=r"sklearn\.preprocessing\._discretization",
            )
            pred, best_iteration = fit_predict_fn(
                model=model,
                X_train=X_train,
                y_train=y_train,
                X_val=X_val,
                y_val=y_val,
            )

        row = {
            "train_start_day": fold["train_start_day"],
            "train_end_day": fold["train_end_day"],
            "embargo_days": fold["embargo_days"],
            "train_day_stride": fold["train_day_stride"],
            "embargo_start_day": fold["embargo_start_day"],
            "embargo_end_day": fold["embargo_end_day"],
            "val_start_day": fold["val_start_day"],
            "val_end_day": fold["val_end_day"],
            "n_train": len(train_fold),
            "n_val": len(val_fold),
            "roc_auc": roc_auc_score(y_val, pred),
            "pr_auc": average_precision_score(y_val, pred),
            "brier": brier_score_loss(y_val, pred),
            "roc_auc_naive": 0.5,
            "pr_auc_naive": average_precision_score(y_val, pred_naive),
            "brier_naive": brier_score_loss(y_val, pred_naive),
            "churn_rate_val": y_val.mean(),
        }

        if best_iteration is not None:
            row["best_iteration"] = best_iteration

        results.append(row)

    return pd.DataFrame(results)


def summarize_cv(cv_results, weight_col="n_val"):
    w = cv_results[weight_col].to_numpy(dtype=float)
    w = w / w.sum()

    def weighted_mean(x):
        return np.sum(w * x)

    def weighted_std(x):
        mu = weighted_mean(x)
        return np.sqrt(np.sum(w * (x - mu) ** 2))

    metric_cols = [
        "roc_auc",
        "pr_auc",
        "brier",
        "roc_auc_naive",
        "pr_auc_naive",
        "brier_naive",
        "churn_rate_val",
    ]

    if "best_iteration" in cv_results.columns:
        metric_cols.append("best_iteration")

    rows = []
    for metric in metric_cols:
        values = cv_results[metric].to_numpy(dtype=float)
        rows.append(
            {
                "metric": metric,
                "mean": weighted_mean(values),
                "std": weighted_std(values),
                "min": np.min(values),
                "max": np.max(values),
            }
        )

    return pd.DataFrame(rows).sort_values("metric").reset_index(drop=True)
