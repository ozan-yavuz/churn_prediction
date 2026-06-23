from copy import copy

import pandas as pd

from configs.column_config import ColumnConfig


def build_config(df: pd.DataFrame) -> ColumnConfig:
    return ColumnConfig(df_processed=df).load()


def copy_config_with_df(config: ColumnConfig, df: pd.DataFrame) -> ColumnConfig:
    updated = copy(config)
    updated.df_processed = df
    return updated.load()
