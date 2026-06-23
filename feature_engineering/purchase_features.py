from typing import Iterable

import numpy as np
import pandas as pd

try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        def decorator(func):
            return func
        return decorator

from configs.column_config import ColumnConfig
from config_helpers import copy_config_with_df


HOUSEHOLD_COL = "household_key"
DAY_COL = "DAY"
BASKET_COL = "BASKET_ID"
ROW_ORDER_COL = "__row_order"

def _restore_order(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.sort_values(ROW_ORDER_COL)
        .drop(columns=[ROW_ORDER_COL])
        .reset_index(drop=True)
    )


def _run_feature_name(kind: str, compare: str, run_length: int, window: int) -> str:
    return f"count_of_consecutive_{kind}_runs_{compare}_{run_length}_last_{window}d"


def _add_trailing_window_features(
    config: ColumnConfig,
    purchase_windows: Iterable[int],
    *,
    df_transaction: pd.DataFrame,
    value_col: str,
    feature_name,
) -> ColumnConfig:
    df = config.df_processed.copy()
    df[ROW_ORDER_COL] = np.arange(len(df))
    daily = (
        df_transaction.groupby([HOUSEHOLD_COL, DAY_COL], as_index=False)
        .agg(purchase_events=(BASKET_COL, "nunique"))
    )
    if value_col == "purchase_day":
        daily[value_col] = (daily["purchase_events"] > 0).astype(float)
        daily = daily[[HOUSEHOLD_COL, DAY_COL, value_col]]
    df = df.merge(daily, on=[HOUSEHOLD_COL, DAY_COL], how="left")
    df[value_col] = df[value_col].fillna(0.0)
    df = df.sort_values([HOUSEHOLD_COL, DAY_COL]).reset_index(drop=True)
    grouped = df.groupby(HOUSEHOLD_COL, sort=False)
    past_col = f"{value_col}_past"
    cum_col = f"cum_{value_col}"
    df[past_col] = grouped[value_col].shift(1).fillna(0.0)
    df[cum_col] = grouped[past_col].cumsum()
    cumulative = df.groupby(HOUSEHOLD_COL, sort=False)[cum_col]

    for window in purchase_windows:
        df[feature_name(window)] = df[cum_col] - cumulative.shift(window).fillna(0.0)
    df = df.drop(columns=[value_col, past_col, cum_col])
    return copy_config_with_df(config, _restore_order(df))


def add_purchase_day_window_features(
    config: ColumnConfig,
    purchase_windows: Iterable[int],
    *,
    df_transaction: pd.DataFrame,
) -> ColumnConfig:
    return _add_trailing_window_features(
        config,
        purchase_windows,
        df_transaction=df_transaction,
        value_col="purchase_day",
        feature_name=lambda window: f"n_purchase_days_last_{window}d",
    )


def add_purchase_window_features(
    config: ColumnConfig,
    purchase_windows: Iterable[int],
    *,
    df_transaction: pd.DataFrame,
) -> ColumnConfig:
    return _add_trailing_window_features(
        config,
        purchase_windows,
        df_transaction=df_transaction,
        value_col="purchase_events",
        feature_name=lambda window: f"purchases_last_{window}d",
    )


@njit(cache=True)
def _build_run_arrays(binary: np.ndarray):
    n = len(binary)
    starts = np.empty(n, dtype=np.int32)
    ends = np.empty(n, dtype=np.int32)
    lengths = np.empty(n, dtype=np.int32)

    count = 0
    i = 0
    while i < n:
        if binary[i] == 1:
            start = i
            while i + 1 < n and binary[i + 1] == 1:
                i += 1
            end = i
            starts[count] = start
            ends[count] = end
            lengths[count] = end - start + 1
            count += 1
        i += 1

    return starts[:count], ends[:count], lengths[:count]


@njit(cache=True)
def _compute_at_least_run_count_window_matrix(
    binary: np.ndarray,
    windows: np.ndarray,
    target_min_run_lengths: np.ndarray,
):
    n = len(binary)
    out = np.zeros((n, len(windows) * len(target_min_run_lengths)), dtype=np.int16)

    run_starts, run_ends, run_lengths = _build_run_arrays(binary)
    n_runs = len(run_starts)

    for window_idx in range(len(windows)):
        window = windows[window_idx]
        add_ptr = 0
        left_ptr = 0
        left_run_ptr = 0
        right_run_ptr = 0
        counts = np.zeros(len(target_min_run_lengths), dtype=np.int16)

        for i in range(n):
            left_bound = i - window + 1
            if left_bound < 0:
                left_bound = 0

            while add_ptr < n_runs and run_ends[add_ptr] <= i:
                run_length = run_lengths[add_ptr]
                for target_idx in range(len(target_min_run_lengths)):
                    if run_length >= target_min_run_lengths[target_idx]:
                        counts[target_idx] += 1
                add_ptr += 1

            while left_ptr < add_ptr and run_starts[left_ptr] < left_bound:
                run_length = run_lengths[left_ptr]
                for target_idx in range(len(target_min_run_lengths)):
                    if run_length >= target_min_run_lengths[target_idx]:
                        counts[target_idx] -= 1
                left_ptr += 1

            left_segment_length = 0
            if n_runs > 0:
                while (
                    left_run_ptr + 1 < n_runs
                    and run_starts[left_run_ptr + 1] <= left_bound
                ):
                    left_run_ptr += 1

                if (
                    run_starts[left_run_ptr] < left_bound
                    and run_ends[left_run_ptr] >= left_bound
                ):
                    left_segment_end = run_ends[left_run_ptr]
                    if left_segment_end > i:
                        left_segment_end = i
                    left_segment_length = left_segment_end - left_bound + 1

            right_segment_length = 0
            if n_runs > 0:
                while (
                    right_run_ptr + 1 < n_runs
                    and run_starts[right_run_ptr + 1] <= i
                ):
                    right_run_ptr += 1

                if (
                    run_starts[right_run_ptr] <= i
                    and run_ends[right_run_ptr] > i
                    and run_starts[right_run_ptr] >= left_bound
                ):
                    right_segment_length = i - run_starts[right_run_ptr] + 1

            base_col_idx = window_idx * len(target_min_run_lengths)
            for target_idx in range(len(target_min_run_lengths)):
                value = counts[target_idx]
                if left_segment_length >= target_min_run_lengths[target_idx]:
                    value += 1
                if right_segment_length >= target_min_run_lengths[target_idx]:
                    value += 1
                out[i, base_col_idx + target_idx] = value

    return out


def add_consecutive_run_count_threshold_features(
    config: ColumnConfig,
    purchase_windows: Iterable[int],
    run_lengths: Iterable[int],
    *,
    df_transaction: pd.DataFrame,
) -> ColumnConfig:
    df = config.df_processed.copy()
    df[ROW_ORDER_COL] = np.arange(len(df))

    daily_activity = (
        df_transaction.groupby([HOUSEHOLD_COL, DAY_COL], as_index=False)
        .agg(n_baskets_day=(BASKET_COL, "nunique"))
    )
    daily_activity["purchase_day"] = (
        daily_activity["n_baskets_day"] > 0
    ).astype(np.int8)

    df = df.merge(
        daily_activity[[HOUSEHOLD_COL, DAY_COL, "purchase_day"]],
        on=[HOUSEHOLD_COL, DAY_COL],
        how="left",
    )
    df["purchase_day"] = df["purchase_day"].fillna(0).astype(np.int8)
    df = df.sort_values([HOUSEHOLD_COL, DAY_COL]).reset_index(drop=True)
    df["purchase_day_past"] = (
        df.groupby(HOUSEHOLD_COL, sort=False)["purchase_day"]
        .shift(1)
        .fillna(0)
        .astype(np.int8)
    )

    purchase_day_past = df["purchase_day_past"].to_numpy(dtype=np.int8)
    household_values = df[HOUSEHOLD_COL].to_numpy()
    group_starts = np.flatnonzero(
        np.r_[True, household_values[1:] != household_values[:-1]]
    )
    group_ends = np.r_[group_starts[1:], len(df)]

    windows_array = np.asarray(purchase_windows, dtype=np.int32)
    run_lengths_array = np.asarray(run_lengths, dtype=np.int32)
    total_runs_array = np.asarray([1], dtype=np.int32)

    feature_arrays: dict[str, np.ndarray] = {}
    for window in purchase_windows:
        for run_length in run_lengths:
            for kind in ("purchase", "no_purchase"):
                for compare in ("ge", "lt"):
                    feature_arrays[_run_feature_name(kind, compare, run_length, window)] = (
                        np.zeros(len(df), dtype=np.int16)
                    )

    n_run_lengths = len(run_lengths)
    for start, end in zip(group_starts, group_ends):
        household_binary = purchase_day_past[start:end]
        purchase_ge = _compute_at_least_run_count_window_matrix(
            household_binary,
            windows_array,
            run_lengths_array,
        )
        no_purchase_ge = _compute_at_least_run_count_window_matrix(
            1 - household_binary,
            windows_array,
            run_lengths_array,
        )
        purchase_total = _compute_at_least_run_count_window_matrix(
            household_binary,
            windows_array,
            total_runs_array,
        )
        no_purchase_total = _compute_at_least_run_count_window_matrix(
            1 - household_binary,
            windows_array,
            total_runs_array,
        )

        for window_idx, window in enumerate(purchase_windows):
            purchase_total_runs = purchase_total[:, window_idx]
            no_purchase_total_runs = no_purchase_total[:, window_idx]
            base_col_idx = window_idx * n_run_lengths

            for run_length_idx, run_length in enumerate(run_lengths):
                col_idx = base_col_idx + run_length_idx

                purchase_ge_name = _run_feature_name("purchase", "ge", run_length, window)
                no_purchase_ge_name = _run_feature_name("no_purchase", "ge", run_length, window)
                purchase_lt_name = _run_feature_name("purchase", "lt", run_length, window)
                no_purchase_lt_name = _run_feature_name("no_purchase", "lt", run_length, window)

                feature_arrays[purchase_ge_name][start:end] = purchase_ge[:, col_idx]
                feature_arrays[no_purchase_ge_name][start:end] = no_purchase_ge[:, col_idx]
                feature_arrays[purchase_lt_name][start:end] = (
                    purchase_total_runs - purchase_ge[:, col_idx]
                )
                feature_arrays[no_purchase_lt_name][start:end] = (
                    no_purchase_total_runs - no_purchase_ge[:, col_idx]
                )

    for feature_name, values in feature_arrays.items():
        df[feature_name] = values

    df = df.drop(columns=["purchase_day", "purchase_day_past"])
    return copy_config_with_df(config, _restore_order(df))
