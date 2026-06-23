from typing import Iterable

import pandas as pd

from configs.column_config import ColumnConfig
from config_helpers import copy_config_with_df

HOUSEHOLD_COL = "household_key"
DEFAULT_DEMOGRAPHIC_COLUMNS = [
    "AGE_DESC",
    "MARITAL_STATUS_CODE",
    "INCOME_DESC",
    "HOMEOWNER_DESC",
    "HH_COMP_DESC",
    "HOUSEHOLD_SIZE_DESC",
    "KID_CATEGORY_DESC",
]

def add_household_demographic_features(config: ColumnConfig, *, df_hh_demographic: pd.DataFrame, demographic_columns: Iterable[str] = DEFAULT_DEMOGRAPHIC_COLUMNS, include_missing_flag: bool = True, missing_feature: str = "DEMOGRAPHICS_MISSING") -> ColumnConfig:
    lookup = (
        df_hh_demographic[[HOUSEHOLD_COL] + demographic_columns]
        .drop_duplicates(subset=[HOUSEHOLD_COL])
        .reset_index(drop=True)
    )
    df = config.df_processed.copy()
    aligned = df[[HOUSEHOLD_COL]].merge(lookup, on=HOUSEHOLD_COL, how="left")
    for column in demographic_columns:
        df[column] = aligned[column]
    for column in demographic_columns:
        df[column] = df[column].astype("category")
    if include_missing_flag:
        df[missing_feature] = (
            aligned[demographic_columns].isna().all(axis=1).astype("category")
        )
    return copy_config_with_df(config, df)
