import pandas as pd

from configs.column_config import ColumnConfig
from feature_engineering.demographic_features import add_household_demographic_features
from feature_engineering.profile_features import add_household_preference_profile_features
from feature_engineering.purchase_features import (
    add_consecutive_run_count_threshold_features,
    add_purchase_day_window_features,
    add_purchase_window_features,
)

HOUSEHOLD_COL = "household_key"
DAY_COL = "DAY"
TARGET_COL = "churn"


def build_selected_feature_config(
    *,
    base_panel: pd.DataFrame,
    selected_features: list[str],
    df_transaction: pd.DataFrame,
    df_hh_demographic: pd.DataFrame,
    df_product: pd.DataFrame,
) -> ColumnConfig:
    cfg = ColumnConfig(df_processed=base_panel.copy()).load()

    cfg = add_consecutive_run_count_threshold_features(
        cfg,
        purchase_windows=[93],
        run_lengths=[86],
        df_transaction=df_transaction,
    )
    cfg = add_consecutive_run_count_threshold_features(
        cfg,
        purchase_windows=[187],
        run_lengths=[169],
        df_transaction=df_transaction,
    )
    cfg = add_purchase_day_window_features(
        cfg,
        purchase_windows=[30],
        df_transaction=df_transaction,
    )
    cfg = add_purchase_window_features(
        cfg,
        purchase_windows=[16, 124],
        df_transaction=df_transaction,
    )
    cfg = add_household_demographic_features(
        cfg,
        df_hh_demographic=df_hh_demographic,
        demographic_columns=["HH_COMP_DESC", "INCOME_DESC"],
        include_missing_flag=False,
    )
    cfg = add_household_preference_profile_features(
        cfg,
        lookbacks=[9],
        entity_cols=["STORE_ID"],
        top_k=2,
        df_transaction=df_transaction,
        df_product=df_product,
    )

    selected_panel = cfg.df_processed[
        [HOUSEHOLD_COL, DAY_COL, TARGET_COL] + selected_features
    ].copy()

    return ColumnConfig(df_processed=selected_panel).load()
