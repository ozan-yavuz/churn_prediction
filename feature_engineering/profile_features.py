from collections import defaultdict, deque
from typing import Iterable

import numpy as np
import pandas as pd

from configs.column_config import ColumnConfig
from config_helpers import copy_config_with_df


HOUSEHOLD_COL = "household_key"
DAY_COL = "DAY"
BASKET_COL = "BASKET_ID"
SPEND_COL = "SALES_VALUE"
PRODUCT_COL = "PRODUCT_ID"
ROW_ORDER_COL = "__row_order"
ENTITY_SPECS = {
    "STORE_ID": {"prefix": "store", "plural": "stores", "score_mode": "basket_count"},
    "DEPARTMENT": {"prefix": "department", "plural": "departments", "score_mode": "spend"},
    "COMMODITY_DESC": {"prefix": "commodity", "plural": "commodities", "score_mode": "spend"},
}

def _prepare_daily_entity_scores(
    df_transaction: pd.DataFrame,
    df_product: pd.DataFrame,
    entity_col: str,
) -> pd.DataFrame:
    if entity_col == "STORE_ID":
        daily_scores = (
            df_transaction.groupby([HOUSEHOLD_COL, DAY_COL, "STORE_ID"], as_index=False)
            .agg(score=(BASKET_COL, "nunique"))
            .rename(columns={"STORE_ID": "__entity"})
        )
        daily_scores["__entity"] = daily_scores["__entity"].astype(str)
        return daily_scores

    tx = (
        df_transaction[[HOUSEHOLD_COL, DAY_COL, SPEND_COL, PRODUCT_COL]]
        .merge(df_product[[PRODUCT_COL, entity_col]], on=PRODUCT_COL, how="left")
        .dropna(subset=[entity_col])
        .copy()
    )
    tx["__entity"] = tx[entity_col].astype(str)
    return (
        tx.groupby([HOUSEHOLD_COL, DAY_COL, "__entity"], as_index=False)
        .agg(score=(SPEND_COL, "sum"))
    )


def _build_day_event_map(
    daily_scores: pd.DataFrame,
) -> dict[object, list[tuple[int, list[str], list[float]]]]:
    grouped = (
        daily_scores.groupby([HOUSEHOLD_COL, DAY_COL], sort=False)
        .agg(entities=("__entity", list), scores=("score", list))
        .reset_index()
    )

    event_map: dict[object, list[tuple[int, list[str], list[float]]]] = defaultdict(list)
    for row in grouped.itertuples(index=False):
        event_map[row.household_key].append(
            (int(row.DAY), list(row.entities), [float(value) for value in row.scores])
        )
    return event_map


def _compute_profile_features_for_household_days(
    panel_days: np.ndarray,
    day_events: list[tuple[int, list[str], list[float]]],
    lookbacks: list[int],
    top_k: int,
) -> dict[int, dict[str, np.ndarray]]:
    outputs_by_lookback: dict[int, dict[str, np.ndarray]] = {}

    for lookback in lookbacks:
        n_rows = len(panel_days)
        top1_entity = np.full(n_rows, "Missing", dtype=object)
        top1_score = np.zeros(n_rows, dtype=float)
        top1_share = np.zeros(n_rows, dtype=float)
        unique_count = np.zeros(n_rows, dtype=float)
        top2_entity = np.full(n_rows, "Missing", dtype=object) if top_k >= 2 else None
        top2_score = np.zeros(n_rows, dtype=float) if top_k >= 2 else None
        top2_share = np.zeros(n_rows, dtype=float) if top_k >= 2 else None
        dominance = np.zeros(n_rows, dtype=float) if top_k >= 2 else None

        score_by_entity: dict[str, float] = {}
        days_by_entity: dict[str, deque[int]] = defaultdict(deque)
        window_events: deque[tuple[int, list[str], list[float]]] = deque()

        event_ptr = 0
        last_snapshot = None
        last_changed = True

        for idx, panel_day in enumerate(panel_days):
            current_day = int(panel_day)
            changed = False

            while event_ptr < len(day_events) and day_events[event_ptr][0] < current_day:
                event_day, entities, scores = day_events[event_ptr]
                window_events.append((event_day, entities, scores))
                for entity, score in zip(entities, scores):
                    score_by_entity[entity] = score_by_entity.get(entity, 0.0) + float(score)
                    days_by_entity[entity].append(event_day)
                event_ptr += 1
                changed = True

            min_day = current_day - lookback
            while window_events and window_events[0][0] < min_day:
                old_day, entities, scores = window_events.popleft()
                for entity, score in zip(entities, scores):
                    new_score = score_by_entity.get(entity, 0.0) - float(score)
                    entity_days = days_by_entity[entity]
                    if entity_days and entity_days[0] == old_day:
                        entity_days.popleft()
                    if new_score <= 1e-12:
                        score_by_entity.pop(entity, None)
                        if not entity_days:
                            days_by_entity.pop(entity, None)
                    else:
                        score_by_entity[entity] = new_score
                        if not entity_days:
                            days_by_entity.pop(entity, None)
                changed = True

            if changed or last_changed or last_snapshot is None:
                for entity in [entity for entity in score_by_entity if not days_by_entity.get(entity)]:
                    score_by_entity.pop(entity, None)
                    days_by_entity.pop(entity, None)

                if score_by_entity:
                    ranked = sorted(
                        score_by_entity.items(),
                        key=lambda item: (-item[1], -days_by_entity[item[0]][-1], item[0]),
                    )
                    total_score = float(sum(score_by_entity.values()))
                    best_entity, best_score = ranked[0]
                    top1_entity[idx] = best_entity
                    top1_score[idx] = best_score
                    top1_share[idx] = best_score / total_score if total_score > 0 else 0.0
                    unique_count[idx] = float(len(ranked))

                    if top_k >= 2:
                        if len(ranked) >= 2:
                            second_entity, second_score_value = ranked[1]
                            top2_entity[idx] = second_entity
                            top2_score[idx] = second_score_value
                            top2_share[idx] = (
                                second_score_value / total_score if total_score > 0 else 0.0
                            )
                        dominance[idx] = top1_share[idx] - top2_share[idx]
                else:
                    top1_entity[idx] = "Missing"
                    if top_k >= 2:
                        top2_entity[idx] = "Missing"

                last_snapshot = (
                    top1_entity[idx],
                    top1_score[idx],
                    top1_share[idx],
                    unique_count[idx],
                    top2_entity[idx] if top_k >= 2 else None,
                    top2_score[idx] if top_k >= 2 else None,
                    top2_share[idx] if top_k >= 2 else None,
                    dominance[idx] if top_k >= 2 else None,
                )
            else:
                top1_entity[idx], top1_score[idx], top1_share[idx], unique_count[idx] = last_snapshot[:4]
                if top_k >= 2:
                    top2_entity[idx], top2_score[idx], top2_share[idx], dominance[idx] = last_snapshot[4:]

            last_changed = changed

        outputs = {"top1_entity": top1_entity, "top1_score": top1_score, "top1_share": top1_share, "unique_count": unique_count}
        if top_k >= 2:
            outputs.update({"top2_entity": top2_entity, "top2_score": top2_score, "top2_share": top2_share, "dominance": dominance})
        outputs_by_lookback[lookback] = outputs

    return outputs_by_lookback


def add_household_preference_profile_features(
    config: ColumnConfig,
    lookbacks: Iterable[int],
    *,
    entity_cols: Iterable[str] = ("STORE_ID", "DEPARTMENT", "COMMODITY_DESC"),
    top_k: int = 2,
    df_transaction: pd.DataFrame,
    df_product: pd.DataFrame,
) -> ColumnConfig:
    df = config.df_processed.copy()
    df[ROW_ORDER_COL] = np.arange(len(df))
    df = df.sort_values([HOUSEHOLD_COL, DAY_COL]).reset_index(drop=True)

    panel_groups = {
        household: (group.index.to_numpy(), group[DAY_COL].to_numpy())
        for household, group in df.groupby(HOUSEHOLD_COL, sort=False)
    }
    categorical_features: list[str] = []

    for entity_col in entity_cols:
        prefix = ENTITY_SPECS[entity_col]["prefix"]
        plural = ENTITY_SPECS[entity_col]["plural"]
        daily_scores = _prepare_daily_entity_scores(df_transaction, df_product, entity_col)
        event_map = _build_day_event_map(daily_scores)

        feature_block: dict[str, np.ndarray] = {}
        for lookback in lookbacks:
            feature_block[f"favorite_{prefix}_top1_last_{lookback}d"] = np.full(len(df), "Missing", dtype=object)
            feature_block[f"favorite_{prefix}_top1_score_last_{lookback}d"] = np.zeros(len(df), dtype=float)
            feature_block[f"favorite_{prefix}_top1_share_last_{lookback}d"] = np.zeros(len(df), dtype=float)
            feature_block[f"n_unique_{plural}_last_{lookback}d"] = np.zeros(len(df), dtype=float)
            categorical_features.append(f"favorite_{prefix}_top1_last_{lookback}d")

            if top_k >= 2:
                feature_block[f"favorite_{prefix}_top2_last_{lookback}d"] = np.full(len(df), "Missing", dtype=object)
                feature_block[f"favorite_{prefix}_top2_score_last_{lookback}d"] = np.zeros(len(df), dtype=float)
                feature_block[f"favorite_{prefix}_top2_share_last_{lookback}d"] = np.zeros(len(df), dtype=float)
                feature_block[f"favorite_{prefix}_dominance_last_{lookback}d"] = np.zeros(len(df), dtype=float)
                categorical_features.append(f"favorite_{prefix}_top2_last_{lookback}d")

        for household, (row_idx, panel_days) in panel_groups.items():
            outputs_by_lookback = _compute_profile_features_for_household_days(
                panel_days,
                event_map.get(household, []),
                lookbacks,
                top_k,
            )

            for lookback, outputs in outputs_by_lookback.items():
                feature_block[f"favorite_{prefix}_top1_last_{lookback}d"][row_idx] = outputs["top1_entity"]
                feature_block[f"favorite_{prefix}_top1_score_last_{lookback}d"][row_idx] = outputs["top1_score"]
                feature_block[f"favorite_{prefix}_top1_share_last_{lookback}d"][row_idx] = outputs["top1_share"]
                feature_block[f"n_unique_{plural}_last_{lookback}d"][row_idx] = outputs["unique_count"]
                if top_k >= 2:
                    feature_block[f"favorite_{prefix}_top2_last_{lookback}d"][row_idx] = outputs["top2_entity"]
                    feature_block[f"favorite_{prefix}_top2_score_last_{lookback}d"][row_idx] = outputs["top2_score"]
                    feature_block[f"favorite_{prefix}_top2_share_last_{lookback}d"][row_idx] = outputs["top2_share"]
                    feature_block[f"favorite_{prefix}_dominance_last_{lookback}d"][row_idx] = outputs["dominance"]

        for feature_name, values in feature_block.items():
            df[feature_name] = values

    if categorical_features:
        df[categorical_features] = (
            df[categorical_features]
            .fillna("Missing")
            .astype(str)
            .astype("category")
        )

    df = (
        df.sort_values(ROW_ORDER_COL)
        .drop(columns=[ROW_ORDER_COL])
        .reset_index(drop=True)
    )
    return copy_config_with_df(config, df)
