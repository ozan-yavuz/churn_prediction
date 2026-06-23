from pathlib import Path

import pandas as pd

HOUSEHOLD_COL = "household_key"
DAY_COL = "DAY"
TARGET_COL = "churn"
TRANSACTION_DATA_PATH = Path("data/transaction_data.csv")

def build_base_churn_panel(*, churn_threshold_days: int = 28) -> pd.DataFrame:
    df_transaction = pd.read_csv(TRANSACTION_DATA_PATH, low_memory=False)
    purchase_days = (
        df_transaction[[HOUSEHOLD_COL, DAY_COL]]
        .drop_duplicates()
        .sort_values([HOUSEHOLD_COL, DAY_COL])
        .reset_index(drop=True)
    )
    first_days = (
        purchase_days.groupby(HOUSEHOLD_COL, as_index=False)[DAY_COL]
        .min()
        .rename(columns={DAY_COL: "first_day"})
    )
    min_day = int(purchase_days[DAY_COL].min())
    max_day = int(purchase_days[DAY_COL].max())
    last_label_day = max_day - churn_threshold_days
    days_df = pd.DataFrame({DAY_COL: range(min_day + 1, last_label_day + 1)})
    panel_df = (
        first_days[[HOUSEHOLD_COL]]
        .merge(days_df, how="cross")
        .merge(first_days, on=HOUSEHOLD_COL, how="left")
    )
    panel_df = (
        panel_df[panel_df["first_day"] < panel_df[DAY_COL]]
        .drop(columns=["first_day"])
        .sort_values([DAY_COL, HOUSEHOLD_COL])
        .reset_index(drop=True)
    )
    future_purchase_days = purchase_days.rename(
        columns={DAY_COL: "__next_purchase_day"}
    ).sort_values(["__next_purchase_day", HOUSEHOLD_COL])
    labeled = pd.merge_asof(
        panel_df,
        future_purchase_days,
        by=HOUSEHOLD_COL,
        left_on=DAY_COL,
        right_on="__next_purchase_day",
        allow_exact_matches=False,
        direction="forward",
    )
    next_gap = labeled["__next_purchase_day"] - labeled[DAY_COL]
    labeled[TARGET_COL] = (
        labeled["__next_purchase_day"].isna()
        | (next_gap > churn_threshold_days)
    ).astype(int)
    return labeled[[HOUSEHOLD_COL, DAY_COL, TARGET_COL]].reset_index(drop=True)
