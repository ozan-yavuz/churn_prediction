from dataclasses import dataclass, field

import pandas as pd


EXCLUDE_COLUMNS = ["household_key", "DAY", "churn"]


@dataclass
class ColumnConfig:
    df_processed: pd.DataFrame

    target_col: str = "churn"
    input_features: list[str] = field(init=False)
    numerical_columns: list[str] = field(init=False)
    categorical_columns: list[str] = field(init=False)

    def load(self) -> "ColumnConfig":
        self.df_processed = self.df_processed.copy()

        self.categorical_columns = self.df_processed.select_dtypes(
            include=["object", "category"]
        ).columns.tolist()

        self.numerical_columns = self.df_processed.select_dtypes(
            include=["number"]
        ).columns.tolist()

        self.numerical_columns = [
            c for c in self.numerical_columns
            if c not in EXCLUDE_COLUMNS
        ]
        self.categorical_columns = [
            c for c in self.categorical_columns
            if c not in EXCLUDE_COLUMNS
        ]

        for col in self.categorical_columns:
            self.df_processed[col] = self.df_processed[col].astype("category")

        self.input_features = self.numerical_columns + self.categorical_columns

        return self
