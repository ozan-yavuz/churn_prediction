from pathlib import Path

import numpy as np
import optuna
import pandas as pd
from tqdm.auto import tqdm

from configs.param_configs import XGBParamConfig
from config_helpers import build_config
from feature_engineering import (
    add_consecutive_run_count_threshold_features,
    add_household_demographic_features,
    add_household_preference_profile_features,
    add_purchase_day_window_features,
    add_purchase_window_features,
)
from pipelines.pipelines import get_xgb_classifier_pipeline
from validation.validation import (
    generate_recent_rolling_window_folds,
    summarize_cv,
    walk_forward_validate,
)


DAY_COL = "DAY"
HOUSEHOLD_COL = "household_key"

DAY_MIN = 2
DAY_MAX = 360
GE_RUN_LENGTH_MIN = 1
LT_RUN_LENGTH_MIN = 2
MAX_CANDIDATE_RESAMPLES_PER_TRIAL = 25

SEARCH_CHURN_THRESHOLD_DAYS = 28
SEARCH_FOLDS = 6
SEARCH_MAX_TOTAL_FEATURES = 20
SEARCH_ROUND_N_TRIALS = 220
SEARCH_ROUND_N_STARTUP_TRIALS = 70
SEARCH_SEED = 1

DEMOGRAPHIC_COLUMNS = [
    "AGE_DESC",
    "MARITAL_STATUS_CODE",
    "INCOME_DESC",
    "HOMEOWNER_DESC",
    "HH_COMP_DESC",
    "HOUSEHOLD_SIZE_DESC",
    "KID_CATEGORY_DESC",
]
DEMOGRAPHIC_FEATURES = DEMOGRAPHIC_COLUMNS + ["DEMOGRAPHICS_MISSING"]

PROFILE_ENTITY_COLS = {
    "store": "STORE_ID",
    "department": "DEPARTMENT",
    "commodity": "COMMODITY_DESC",
}
PROFILE_PLURALS = {
    "store": "stores",
    "department": "departments",
    "commodity": "commodities",
}

FEATURE_FAMILIES = [
    "demographic",
    "purchase_window",
    "purchase_day_window",
    "purchase_run_ge",
    "no_purchase_run_ge",
    "purchase_run_lt",
    "no_purchase_run_lt",
    "profile_top1_score",
    "profile_top1_share",
    "profile_top2_score",
    "profile_top2_share",
    "profile_dominance",
    "profile_n_unique",
    "profile_department_top1_category",
    "profile_department_top2_category",
]


def unique_in_order(items):
    out = []
    seen = set()
    for item in items:
        if item not in seen:
            out.append(item)
            seen.add(item)
    return out


def build_search_folds(config):
    all_folds = generate_recent_rolling_window_folds(config=config)
    return all_folds[:SEARCH_FOLDS]


def fold_signature(folds):
    return [
        (
            int(fold["val_start_day"]),
            int(fold["val_end_day"]),
            int(len(fold["val"])),
        )
        for fold in folds
    ]


def build_fold_plan_df(folds):
    return pd.DataFrame(
        [
            {
                "fold_id": idx + 1,
                "train_start_day": (
                    int(fold["train_start_day"])
                    if fold.get("train_start_day") is not None
                    else np.nan
                ),
                "train_end_day": (
                    int(fold["train_end_day"])
                    if fold.get("train_end_day") is not None
                    else np.nan
                ),
                "val_start_day": int(fold["val_start_day"]),
                "val_end_day": int(fold["val_end_day"]),
                "embargo_days": int(fold.get("embargo_days", 28)),
                "n_train_rows": int(len(fold["train"])),
                "n_val_rows": int(len(fold["val"])),
            }
            for idx, fold in enumerate(folds)
        ]
    )


def _summarize_cv_summary(summary_df):
    summary = summary_df.set_index("metric")
    return {
        "pr_auc": float(summary.loc["pr_auc", "mean"]),
        "roc_auc": float(summary.loc["roc_auc", "mean"]),
        "brier": float(summary.loc["brier", "mean"]),
        "brier_std": float(summary.loc["brier", "std"]),
    }


def _sample_candidate_feature(
    trial,
    *,
    prefix="",
):
    def p(name):
        return f"{prefix}{name}" if prefix else name

    family = trial.suggest_categorical(p("candidate_family"), FEATURE_FAMILIES)

    if family == "demographic":
        feature_name = trial.suggest_categorical(
            p("demographic_feature"),
            DEMOGRAPHIC_FEATURES,
        )
        meta = {
            "family": family,
        }
        return feature_name, meta

    if family == "purchase_window":
        day = int(trial.suggest_int(p("purchase_window_day"), DAY_MIN, DAY_MAX))
        feature_name = f"purchases_last_{day}d"
        meta = {
            "family": family,
            "day": day,
        }
        return feature_name, meta

    if family == "purchase_day_window":
        day = int(trial.suggest_int(p("purchase_day_window_day"), DAY_MIN, DAY_MAX))
        feature_name = f"n_purchase_days_last_{day}d"
        meta = {
            "family": family,
            "day": day,
        }
        return feature_name, meta

    if family == "purchase_run_ge":
        window = int(trial.suggest_int(p("purchase_run_ge_window"), DAY_MIN, DAY_MAX))
        run_length = int(
            trial.suggest_int(
                p("purchase_run_ge_run_length"),
                GE_RUN_LENGTH_MIN,
                window,
            )
        )
        feature_name = (
            f"count_of_consecutive_purchase_runs_ge_{run_length}_last_{window}d"
        )
        meta = {
            "family": family,
            "window": window,
            "run_length": run_length,
        }
        return feature_name, meta

    if family == "no_purchase_run_ge":
        window = int(
            trial.suggest_int(p("no_purchase_run_ge_window"), DAY_MIN, DAY_MAX)
        )
        run_length = int(
            trial.suggest_int(
                p("no_purchase_run_ge_run_length"),
                GE_RUN_LENGTH_MIN,
                window,
            )
        )
        feature_name = (
            f"count_of_consecutive_no_purchase_runs_ge_{run_length}_last_{window}d"
        )
        meta = {
            "family": family,
            "window": window,
            "run_length": run_length,
        }
        return feature_name, meta

    if family == "purchase_run_lt":
        window = int(trial.suggest_int(p("purchase_run_lt_window"), DAY_MIN, DAY_MAX))
        run_length = int(
            trial.suggest_int(
                p("purchase_run_lt_run_length"),
                LT_RUN_LENGTH_MIN,
                window,
            )
        )
        feature_name = (
            f"count_of_consecutive_purchase_runs_lt_{run_length}_last_{window}d"
        )
        meta = {
            "family": family,
            "window": window,
            "run_length": run_length,
        }
        return feature_name, meta

    if family == "no_purchase_run_lt":
        window = int(
            trial.suggest_int(p("no_purchase_run_lt_window"), DAY_MIN, DAY_MAX)
        )
        run_length = int(
            trial.suggest_int(
                p("no_purchase_run_lt_run_length"),
                LT_RUN_LENGTH_MIN,
                window,
            )
        )
        feature_name = (
            f"count_of_consecutive_no_purchase_runs_lt_{run_length}_last_{window}d"
        )
        meta = {
            "family": family,
            "window": window,
            "run_length": run_length,
        }
        return feature_name, meta

    if family in {
        "profile_top1_score",
        "profile_top1_share",
        "profile_top2_score",
        "profile_top2_share",
        "profile_dominance",
        "profile_n_unique",
    }:
        entity = trial.suggest_categorical(
            p(f"{family}_entity"),
            ["store", "department", "commodity"],
        )
        lookback = int(trial.suggest_int(p(f"{family}_lookback"), DAY_MIN, DAY_MAX))

        if family == "profile_top1_score":
            feature_name = f"favorite_{entity}_top1_score_last_{lookback}d"
        elif family == "profile_top1_share":
            feature_name = f"favorite_{entity}_top1_share_last_{lookback}d"
        elif family == "profile_top2_score":
            feature_name = f"favorite_{entity}_top2_score_last_{lookback}d"
        elif family == "profile_top2_share":
            feature_name = f"favorite_{entity}_top2_share_last_{lookback}d"
        elif family == "profile_dominance":
            feature_name = f"favorite_{entity}_dominance_last_{lookback}d"
        else:
            feature_name = f"n_unique_{PROFILE_PLURALS[entity]}_last_{lookback}d"

        meta = {
            "family": family,
            "entity": entity,
            "lookback": lookback,
        }
        return feature_name, meta

    if family == "profile_department_top1_category":
        lookback = int(
            trial.suggest_int(
                p("profile_department_top1_category_lookback"),
                DAY_MIN,
                DAY_MAX,
            )
        )
        feature_name = f"favorite_department_top1_last_{lookback}d"
        meta = {
            "family": family,
            "lookback": lookback,
        }
        return feature_name, meta

    if family == "profile_department_top2_category":
        lookback = int(
            trial.suggest_int(
                p("profile_department_top2_category_lookback"),
                DAY_MIN,
                DAY_MAX,
            )
        )
        feature_name = f"favorite_department_top2_last_{lookback}d"
        meta = {
            "family": family,
            "lookback": lookback,
        }
        return feature_name, meta

    raise ValueError(f"Unsupported family: {family}")


def _draw_unique_candidate(
    trial,
    *,
    round_seen_features,
    selected_feature_set,
    max_resamples=MAX_CANDIDATE_RESAMPLES_PER_TRIAL,
):
    last_feature = None
    last_meta = None
    last_reason = None

    for retry_idx in range(max_resamples):
        candidate_feature, candidate_meta = _sample_candidate_feature(
            trial,
            prefix=f"retry{retry_idx}__",
        )
        last_feature = candidate_feature
        last_meta = candidate_meta

        if candidate_feature in selected_feature_set:
            last_reason = "duplicate_of_selected"
            continue

        if candidate_feature in round_seen_features:
            last_reason = "duplicate_within_round"
            continue

        round_seen_features.add(candidate_feature)
        return candidate_feature, candidate_meta, ""

    return (
        last_feature,
        last_meta,
        f"{last_reason or 'duplicate'}_exhausted_after_{max_resamples}_resamples",
    )


def _cache_feature_series(
    feature_name,
    meta,
    *,
    base_panel,
    df_transaction,
    df_hh_demographic,
    df_product,
    feature_series_cache,
):
    if feature_name in feature_series_cache:
        return

    cfg = build_config(base_panel.copy())
    family = meta["family"]

    if family == "demographic":
        if feature_name == "DEMOGRAPHICS_MISSING":
            cfg = add_household_demographic_features(
                cfg,
                df_hh_demographic=df_hh_demographic,
                demographic_columns=DEMOGRAPHIC_COLUMNS,
                include_missing_flag=True,
                missing_feature="DEMOGRAPHICS_MISSING",
            )
        else:
            cfg = add_household_demographic_features(
                cfg,
                df_hh_demographic=df_hh_demographic,
                demographic_columns=[feature_name],
                include_missing_flag=False,
            )

    elif family == "purchase_window":
        cfg = add_purchase_window_features(
            cfg,
            purchase_windows=[meta["day"]],
            df_transaction=df_transaction,
        )

    elif family == "purchase_day_window":
        cfg = add_purchase_day_window_features(
            cfg,
            purchase_windows=[meta["day"]],
            df_transaction=df_transaction,
        )

    elif family in {
        "purchase_run_ge",
        "no_purchase_run_ge",
        "purchase_run_lt",
        "no_purchase_run_lt",
    }:
        cfg = add_consecutive_run_count_threshold_features(
            cfg,
            purchase_windows=[meta["window"]],
            run_lengths=[meta["run_length"]],
            df_transaction=df_transaction,
        )

    elif family in {
        "profile_top1_score",
        "profile_top1_share",
        "profile_top2_score",
        "profile_top2_share",
        "profile_dominance",
        "profile_n_unique",
    }:
        entity_col = PROFILE_ENTITY_COLS[meta["entity"]]
        top_k = (
            1
            if family in {"profile_top1_score", "profile_top1_share", "profile_n_unique"}
            else 2
        )
        cfg = add_household_preference_profile_features(
            cfg,
            lookbacks=[meta["lookback"]],
            entity_cols=[entity_col],
            top_k=top_k,
            df_transaction=df_transaction,
            df_product=df_product,
        )

    elif family == "profile_department_top1_category":
        cfg = add_household_preference_profile_features(
            cfg,
            lookbacks=[meta["lookback"]],
            entity_cols=["DEPARTMENT"],
            top_k=1,
            df_transaction=df_transaction,
            df_product=df_product,
        )

    elif family == "profile_department_top2_category":
        cfg = add_household_preference_profile_features(
            cfg,
            lookbacks=[meta["lookback"]],
            entity_cols=["DEPARTMENT"],
            top_k=2,
            df_transaction=df_transaction,
            df_product=df_product,
        )

    else:
        raise ValueError(f"Unsupported family in cache build: {family}")

    if feature_name not in cfg.df_processed.columns:
        raise ValueError(f"Feature was not built as expected: {feature_name}")

    feature_series_cache[feature_name] = (
        cfg.df_processed[feature_name].reset_index(drop=True).copy()
    )


def _build_config_from_features(base_panel, feature_series_cache, selected_features):
    selected_features = unique_in_order(selected_features)
    df = base_panel.copy().reset_index(drop=True)

    for feature_name in selected_features:
        if feature_name not in feature_series_cache:
            raise ValueError(f"Feature not cached yet: {feature_name}")
        df[feature_name] = feature_series_cache[feature_name].values

    return build_config(df)


def evaluate_feature_set(
    *,
    base_panel,
    feature_series_cache,
    selected_features,
):
    selected_features = unique_in_order(selected_features)
    cfg = _build_config_from_features(base_panel, feature_series_cache, selected_features)

    folds = build_search_folds(cfg)

    pipeline = get_xgb_classifier_pipeline(
        data_config=cfg,
        param_config=XGBParamConfig(),
    )
    results = walk_forward_validate(
        model=pipeline,
        folds=folds,
        config=cfg,
    )
    summary = summarize_cv(results)
    return _summarize_cv_summary(summary)


def run_forward_add_one_feature_search(
    *,
    base_panel,
    df_transaction,
    df_hh_demographic,
    df_product,
    max_total_features=SEARCH_MAX_TOTAL_FEATURES,
    seed=SEARCH_SEED,
):
    feature_series_cache = {}

    selected_features = []
    selected_metrics = None

    accepted_feature_rows = []

    previous_verbosity = optuna.logging.get_verbosity()
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    try:
        for round_idx in range(1, max_total_features + 1):
            label = f"forward_add_round_brier_{round_idx}"

            sampler = optuna.samplers.TPESampler(
                seed=seed,
                n_startup_trials=SEARCH_ROUND_N_STARTUP_TRIALS,
            )
            study = optuna.create_study(
                direction="minimize",
                sampler=sampler,
                study_name=label,
            )

            best_round_feature = None
            best_round_family = None
            best_round_metrics = None

            selected_feature_set = set(selected_features)
            round_seen_features = set(selected_features)

            iterator = tqdm(range(SEARCH_ROUND_N_TRIALS), desc=label)

            for _ in iterator:
                trial = study.ask()

                candidate_feature, candidate_meta, duplicate_reason = _draw_unique_candidate(
                    trial,
                    round_seen_features=round_seen_features,
                    selected_feature_set=selected_feature_set,
                    max_resamples=MAX_CANDIDATE_RESAMPLES_PER_TRIAL,
                )

                if duplicate_reason:
                    value = 1e9
                    study.tell(trial, value)
                    continue

                _cache_feature_series(
                    candidate_feature,
                    candidate_meta,
                    base_panel=base_panel,
                    df_transaction=df_transaction,
                    df_hh_demographic=df_hh_demographic,
                    df_product=df_product,
                    feature_series_cache=feature_series_cache,
                )
                candidate_feature_set = selected_features + [candidate_feature]

                metrics = evaluate_feature_set(
                    base_panel=base_panel,
                    feature_series_cache=feature_series_cache,
                    selected_features=candidate_feature_set,
                )
                value = metrics["brier"]
                study.tell(trial, value)

                if best_round_metrics is None or value < best_round_metrics["brier"]:
                    best_round_feature = candidate_feature
                    best_round_family = candidate_meta["family"]
                    best_round_metrics = dict(metrics)

            iterator.close()

            if best_round_metrics is None or best_round_feature is None:
                print(f"Round {round_idx}: no valid candidate found. Stopping.")
                break

            if selected_metrics is None:
                should_accept = True
            else:
                should_accept = best_round_metrics["brier"] < selected_metrics["brier"]

            if should_accept:
                selected_features.append(best_round_feature)
                selected_features = unique_in_order(selected_features)
                selected_metrics = dict(best_round_metrics)

                accepted_feature_rows.append(
                    {
                        "step": len(selected_features),
                        "feature": best_round_feature,
                        "family": best_round_family,
                        "search_brier_after_accept": selected_metrics["brier"],
                    }
                )
                print(
                    f"Round {round_idx}: accepted {best_round_feature} "
                    f"(family={best_round_family}) | "
                    f"brier={selected_metrics['brier']:.6f} | "
                    f"brier_std={selected_metrics['brier_std']:.6f}"
                )
            else:
                print(
                    f"Round {round_idx}: no improvement. Best candidate was "
                    f"{best_round_feature} (family={best_round_family}) | "
                    f"candidate_brier={best_round_metrics['brier']:.6f} | "
                    f"candidate_brier_std={best_round_metrics['brier_std']:.6f} | "
                    f"selected_brier={selected_metrics['brier']:.6f}"
                )
                break
    finally:
        optuna.logging.set_verbosity(previous_verbosity)

    if len(selected_features) == 0:
        raise ValueError("No features were accepted. Nothing to evaluate.")

    accepted_features_df = pd.DataFrame(accepted_feature_rows)

    final_search_summary_df = pd.DataFrame(
        [
            {
                "n_selected_features": len(selected_features),
                "brier": selected_metrics["brier"],
                "brier_std": selected_metrics["brier_std"],
                "pr_auc": selected_metrics["pr_auc"],
                "roc_auc": selected_metrics["roc_auc"],
            }
        ]
    )

    return {
        "accepted_features_df": accepted_features_df,
        "final_search_summary_df": final_search_summary_df,
    }


def save_forward_search_artifacts(search_output, artifact_dir):
    artifact_dir = Path(artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    final_selected_features_df = search_output["accepted_features_df"][
        ["step", "feature", "family"]
    ].copy()
    final_selected_features_df.to_csv(
        artifact_dir / "final_selected_features.csv",
        index=False,
    )

    search_output["final_search_summary_df"].to_csv(
        artifact_dir / "final_search_summary.csv",
        index=False,
    )
