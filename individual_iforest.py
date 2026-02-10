from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler


# =================
# Config
# =================

@dataclass(frozen=True)
class IndividualForestConfig:
    """
    Individual (within-client) novelty scoring via IsolationForest per INN and per side.

    Важно:
    - Это НЕ "общий риск" и НЕ сравнимо между клиентами напрямую.
    - Основной выход: percent-rank внутри ИНН (0..1) = "нетипичность".
    """
    min_tx_per_inn: int = 30

    # If None -> adaptive contamination per INN
    contamination: Optional[float] = None
    min_anom: int = 3
    max_anom: int = 10
    min_c: float = 0.02
    max_c: float = 0.20

    n_estimators: int = 300
    random_state: int = 42
    max_samples: str | int | float = "auto"
    n_jobs: int = 1  # в проде лучше 1, если сверху есть параллелизм

    confidence_denominator: int = 200

    # Optional ускорение: train на подвыборке, score на всех
    max_train_samples_per_inn: Optional[int] = 5000


# =================
# Feature columns
# =================

DEFAULT_FEAT_COLS: list[str] = [
    "amount", "log_amount",
    "roll_cnt_30d", "roll_mean_30d", "roll_std_30d",
    "amount_spike_ratio_7d", "tx_rate_spike_7d", "amount_volatility_30d",
    "accel_ratio_7d", "to_p95_ratio", "new_counterparty_ratio",
    "fan_ratio", "volatility_z",
    "daily_total", "daily_txn_cnt",
    "in_out_ratio_30d", "net_flow_ratio_7d",
    "transit_same_day_flag", "round_large_amount", "client_round_ratio_30d",
    "purpose_len", "purpose_digits_ratio", "purpose_upper_ratio",
    "is_weekend", "is_month_end", "is_quarter_end", "is_year_end",
    "log_days_since_last",
    "rel_amount_to_mean30d",
]


# =================
# Helpers
# =================

def _adaptive_contamination(
    n_samples: int,
    *,
    min_anom: int,
    max_anom: int,
    min_c: float,
    max_c: float,
) -> float:
    """
    Хотим примерно min_anom..max_anom аномалий на ИНН, но ограничиваемся [min_c, max_c].
    """
    if n_samples <= 0:
        return min_c
    target = max(min_anom / n_samples, min_c)
    target = min(target, max_anom / n_samples)
    return float(np.clip(target, min_c, max_c))


def _ensure_cols_inplace(df: pd.DataFrame, cols: Iterable[str], fill_value: float = 0.0) -> None:
    """
    Гарантируем наличие колонок без лишних копий df.
    """
    for c in cols:
        if c not in df.columns:
            df[c] = fill_value


def _safe_float_matrix(df: pd.DataFrame, cols: list[str]) -> np.ndarray:
    """
    Готовим матрицу признаков:
    - inf -> 0
    - nan -> 0
    """
    X = df[cols].replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return X.astype(np.float64, copy=False).to_numpy()


def _confidence_from_counts(counts: pd.Series, denom: int) -> pd.Series:
    """
    Векторная confidence по размеру истории: log1p(n)/log1p(denom).
    """
    n = counts.fillna(0).astype(np.float64)
    return (np.log1p(n) / np.log1p(float(denom))).clip(0.0, 1.0)


def _rel_amount_to_mean(amount: pd.Series, mean30: pd.Series) -> pd.Series:
    v = amount / (mean30.replace(0, np.nan) + 1e-6)
    return v.replace([np.inf, -np.inf], 0.0).fillna(0.0)


# =================
# Main API
# =================

def add_individual_iforest_scores(
    df: pd.DataFrame,
    *,
    config: IndividualForestConfig = IndividualForestConfig(),
    feat_cols: Optional[list[str]] = None,
) -> pd.DataFrame:
    """
    Добавляет индивидуальные поведенческие скора к df.

    Возвращает копию df + колонки:
      - iforest_score_debit_raw, iforest_score_debit_rank
      - iforest_score_credit_raw, iforest_score_credit_rank
      - iforest_individual_raw, iforest_individual_rank
      - iforest_individual_confidence
    """
    if feat_cols is None:
        feat_cols = DEFAULT_FEAT_COLS

    # --- базовая валидация входа ---
    required = {"txn_id", "amount", "debit_inn", "credit_inn"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Input df is missing required columns: {sorted(missing)}")

    df0 = df.copy()

    # дата опциональна (но полезна)
    if "date" in df0.columns:
        df0["date"] = pd.to_datetime(df0["date"], errors="coerce")

    # amount
    df0["amount"] = pd.to_numeric(df0["amount"], errors="coerce").fillna(0.0).astype(np.float64)

    # log_amount
    if "log_amount" not in df0.columns:
        df0["log_amount"] = np.log1p(df0["amount"].clip(lower=0))

    # ---- mapping ролевых колонок (унификация) ----
    debit_map = {
        "roll_cnt_30d": "debit_roll_cnt_30d",
        "roll_mean_30d": "debit_roll_mean_30d",
        "roll_std_30d": "debit_roll_std_30d",
        "amount_spike_ratio_7d": "debit_amount_spike_ratio_7d",
        "tx_rate_spike_7d": "debit_tx_rate_spike_7d",
        "amount_volatility_30d": "debit_amount_volatility_30d",
        "accel_ratio_7d": "debit_accel_ratio_7d",
        "to_p95_ratio": "debit_to_p95_ratio",
        "new_counterparty_ratio": "debit_new_counterparty_ratio",
        "fan_ratio": "debit_fan_out_ratio",
        "volatility_z": "debit_volatility_z",
        "daily_total": "daily_total_debit",
        "daily_txn_cnt": "daily_debit_transaction_count",
        "log_days_since_last": "log_days_since_last_txn_debit",
    }

    credit_map = {
        "roll_cnt_30d": "credit_roll_cnt_30d",
        "roll_mean_30d": "credit_roll_mean_30d",
        "roll_std_30d": "credit_roll_std_30d",
        "amount_spike_ratio_7d": "credit_amount_spike_ratio_7d",
        "tx_rate_spike_7d": "credit_tx_rate_spike_7d",
        "amount_volatility_30d": "credit_amount_volatility_30d",
        "accel_ratio_7d": "credit_accel_ratio_7d",
        "to_p95_ratio": "credit_to_p95_ratio",
        "new_counterparty_ratio": "credit_new_counterparty_ratio",
        "fan_ratio": "credit_fan_in_ratio",
        "volatility_z": "credit_volatility_z",
        "daily_total": "daily_total_credit",
        "daily_txn_cnt": "daily_credit_transaction_count",
        "log_days_since_last": "log_days_since_last_txn_credit",
    }

    common_cols = [
        "in_out_ratio_30d",
        "net_flow_ratio_7d",
        "transit_same_day_flag",
        "round_large_amount",
        "client_round_ratio_30d",
        "purpose_len",
        "purpose_digits_ratio",
        "purpose_upper_ratio",
        "is_weekend",
        "is_month_end",
        "is_quarter_end",
        "is_year_end",
    ]

    # заполним отсутствующие колонки нулями (устойчивость пайплайна)
    _ensure_cols_inplace(df0, common_cols, 0.0)
    _ensure_cols_inplace(df0, debit_map.values(), 0.0)
    _ensure_cols_inplace(df0, credit_map.values(), 0.0)

    # log_days_since_last если надо (опционально)
    if "days_since_last_txn_debit" in df0.columns and "log_days_since_last_txn_debit" not in df0.columns:
        df0["log_days_since_last_txn_debit"] = np.log1p(pd.to_numeric(df0["days_since_last_txn_debit"], errors="coerce").fillna(0.0))
    if "days_since_last_txn_credit" in df0.columns and "log_days_since_last_txn_credit" not in df0.columns:
        df0["log_days_since_last_txn_credit"] = np.log1p(pd.to_numeric(df0["days_since_last_txn_credit"], errors="coerce").fillna(0.0))

    # --- 1) строим deb/cred "длинные" таблицы ---
    base_cols = ["txn_id"]
    if "date" in df0.columns:
        base_cols.append("date")

    # debit
    deb = pd.DataFrame({
        "txn_id": df0["txn_id"],
        "inn": df0["debit_inn"].astype(str),
        "amount": df0["amount"],
        "log_amount": df0["log_amount"],
    })
    if "date" in df0.columns:
        deb["date"] = df0["date"]

    for unified, real in debit_map.items():
        deb[unified] = pd.to_numeric(df0[real], errors="coerce").fillna(0.0).astype(np.float64)

    for c in common_cols:
        deb[c] = pd.to_numeric(df0[c], errors="coerce").fillna(0.0).astype(np.float64)

    deb["rel_amount_to_mean30d"] = _rel_amount_to_mean(deb["amount"], deb["roll_mean_30d"])

    # credit
    cred = pd.DataFrame({
        "txn_id": df0["txn_id"],
        "inn": df0["credit_inn"].astype(str),
        "amount": df0["amount"],
        "log_amount": df0["log_amount"],
    })
    if "date" in df0.columns:
        cred["date"] = df0["date"]

    for unified, real in credit_map.items():
        cred[unified] = pd.to_numeric(df0[real], errors="coerce").fillna(0.0).astype(np.float64)

    for c in common_cols:
        cred[c] = pd.to_numeric(df0[c], errors="coerce").fillna(0.0).astype(np.float64)

    cred["rel_amount_to_mean30d"] = _rel_amount_to_mean(cred["amount"], cred["roll_mean_30d"])

    # --- 2) eligibility ---
    counts_deb = deb.groupby("inn", sort=False).size()
    counts_cred = cred.groupby("inn", sort=False).size()
    total_counts = counts_deb.add(counts_cred, fill_value=0).astype(int)

    total_eligible = set(total_counts[total_counts >= config.min_tx_per_inn].index)
    deb_eligible = set(counts_deb[counts_deb >= config.min_tx_per_inn].index) & total_eligible
    cred_eligible = set(counts_cred[counts_cred >= config.min_tx_per_inn].index) & total_eligible

    deb_w = deb[deb["inn"].isin(deb_eligible)].copy()
    cred_w = cred[cred["inn"].isin(cred_eligible)].copy()

    # если никто не прошел порог — просто вернем df с пустыми колонками
    out = df0.copy()
    out["iforest_score_debit_raw"] = np.nan
    out["iforest_score_debit_rank"] = np.nan
    out["iforest_score_credit_raw"] = np.nan
    out["iforest_score_credit_rank"] = np.nan
    out["iforest_individual_raw"] = np.nan
    out["iforest_individual_rank"] = np.nan

    # confidence (векторно, без apply)
    # По умолчанию считаем "клиент" = debit_inn, можно изменить при необходимости
    debit_counts = out["debit_inn"].astype(str).map(total_counts).astype("float")
    out["iforest_individual_confidence"] = _confidence_from_counts(debit_counts, config.confidence_denominator)

    if deb_w.empty and cred_w.empty:
        return out

    # убедимся, что все фичи доступны
    _ensure_cols_inplace(deb_w, feat_cols, 0.0)
    _ensure_cols_inplace(cred_w, feat_cols, 0.0)

    # параметры модели
    iso_base_params = dict(
        n_estimators=config.n_estimators,
        random_state=config.random_state,
        bootstrap=False,
        n_jobs=config.n_jobs,
        max_samples=config.max_samples,
    )

    # заранее создаем колонки в deb_w/cred_w
    deb_w["iforest_score_debit_raw"] = np.nan
    deb_w["iforest_score_debit_rank"] = np.nan
    cred_w["iforest_score_credit_raw"] = np.nan
    cred_w["iforest_score_credit_rank"] = np.nan

    rng = np.random.default_rng(config.random_state)

    # --- 3) fit/score per INN: debit ---
    for inn, sub in deb_w.groupby("inn", sort=False):
        n = len(sub)
        if n < config.min_tx_per_inn:
            continue

        X_all = _safe_float_matrix(sub, feat_cols)
        scaler = StandardScaler()
        Xs_all = scaler.fit_transform(X_all)

        cont = float(config.contamination) if config.contamination is not None else _adaptive_contamination(
            n,
            min_anom=config.min_anom,
            max_anom=config.max_anom,
            min_c=config.min_c,
            max_c=config.max_c,
        )

        iso = IsolationForest(contamination=cont, **iso_base_params)

        # ускорение: fit на подвыборке, score на всех
        if config.max_train_samples_per_inn is not None and n > config.max_train_samples_per_inn:
            idx = rng.choice(n, size=config.max_train_samples_per_inn, replace=False)
            iso.fit(Xs_all[idx])
        else:
            iso.fit(Xs_all)

        raw = -iso.score_samples(Xs_all)  # больше = более нетипично
        # rank внутри ИНН
        rank = pd.Series(raw, index=sub.index).rank(method="average", pct=True).astype(float)

        deb_w.loc[sub.index, "iforest_score_debit_raw"] = raw
        deb_w.loc[sub.index, "iforest_score_debit_rank"] = rank.values

    # --- 4) fit/score per INN: credit ---
    for inn, sub in cred_w.groupby("inn", sort=False):
        n = len(sub)
        if n < config.min_tx_per_inn:
            continue

        X_all = _safe_float_matrix(sub, feat_cols)
        scaler = StandardScaler()
        Xs_all = scaler.fit_transform(X_all)

        cont = float(config.contamination) if config.contamination is not None else _adaptive_contamination(
            n,
            min_anom=config.min_anom,
            max_anom=config.max_anom,
            min_c=config.min_c,
            max_c=config.max_c,
        )

        iso = IsolationForest(contamination=cont, **iso_base_params)

        if config.max_train_samples_per_inn is not None and n > config.max_train_samples_per_inn:
            idx = rng.choice(n, size=config.max_train_samples_per_inn, replace=False)
            iso.fit(Xs_all[idx])
        else:
            iso.fit(Xs_all)

        raw = -iso.score_samples(Xs_all)
        rank = pd.Series(raw, index=sub.index).rank(method="average", pct=True).astype(float)

        cred_w.loc[sub.index, "iforest_score_credit_raw"] = raw
        cred_w.loc[sub.index, "iforest_score_credit_rank"] = rank.values

    # --- 5) merge результатов назад ---
    if not deb_w.empty:
        out = out.merge(
            deb_w[["txn_id", "iforest_score_debit_raw", "iforest_score_debit_rank"]],
            on="txn_id",
            how="left",
        )
    else:
        out["iforest_score_debit_raw"] = np.nan
        out["iforest_score_debit_rank"] = np.nan

    if not cred_w.empty:
        out = out.merge(
            cred_w[["txn_id", "iforest_score_credit_raw", "iforest_score_credit_rank"]],
            on="txn_id",
            how="left",
        )
    else:
        out["iforest_score_credit_raw"] = np.nan
        out["iforest_score_credit_rank"] = np.nan

    # --- 6) итоговые поля ---
    out["iforest_individual_raw"] = out[["iforest_score_debit_raw", "iforest_score_credit_raw"]].max(axis=1)
    out["iforest_individual_rank"] = out[["iforest_score_debit_rank", "iforest_score_credit_rank"]].max(axis=1)

    return out
