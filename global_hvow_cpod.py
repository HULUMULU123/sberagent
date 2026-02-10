from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np 
import pandas as pd
from sklearn.preprocessing import StandardScaler

from pyod.models.hbos import HBOS
from pyod.models.copod import COPOD


# ==============
# Config
# ==============

@dataclass(frozen=True)
class GlobalHBOSCpodConfig:
    '''
    Глобавльный слой: аномалии по всей выборке
    Цель: найти странные операции среди всех
    '''

    contamination: float = 0.02
    use_scaler: bool = True

    # Если операций очень много, можно учить модель на сэмпле, а скорить на всех
    fit_sample_size: Optional[int] = None
    random_state: int = 42

    # Сдвиг/масштаб: лог-преобразования хвостов
    add_log_features: bool = True

# ==============
# Default feature list
# ==============
# Перечислены глобальные признаки
# SVD колонки добавляем автоматически по префиксу
BASE_GLOBAL_FEATURES: list[str] = [
    "amount",

    # дебет окна
    "debit_roll_cnt_30d", "debit_roll_mean_30d", "debit_roll_std_30d",
    "debit_amount_spike_ratio_7d", "debit_tx_rate_spike_7d", "debit_amount_volatility_30d",

    # кредит окна
    "credit_roll_cnt_30d", "credit_roll_mean_30d", "credit_roll_std_30d",
    "credit_amount_spike_ratio_7d", "credit_tx_rate_spike_7d", "credit_amount_volatility_30d",

    # активность в день
    "daily_debit_transaction_count", "daily_credit_transaction_count",

    # доли в суточном объеме
    "daily_debit_percent", "daily_credit_percent",

    # интервалы
    "days_since_last_txn_debit", "days_since_last_txn_credit",

    # fan-in/out
    "debit_fan_out_ratio", "credit_fan_in_ratio",

    # дисбаланс потоков
    "in_out_ratio_30d",

    # округление суммы
    "round_large_amount",

    # календарь
    "day_of_week", "is_weekend", "is_month_end",

    # флаг по назначению (если есть)
    "purpose_stopword_high",
]


# ===========
# Helpers global layer
# ===========

def _ensure_cols_inplace(
        df: pd.DataFrame,
        cols: Iterable[str],
        fill_value: float = 0.0
) -> None:
    for c in cols:
        if c not in df.columns:
            df[c] = fill_value


def _find_svd_cols(
        df: pd.DataFrame,
        prefix: str = 'purpose_svd'
) -> list[str]:
    cols = [c for c in df.columns if c.startswith(prefix)]

    def _key(name:str) -> int:
        try: 
            return int(name.split(prefix, 1)[1])
        except Exception:
            return 10**9
    return sorted(cols, key=_key)


def _to_float_inplace(
        df: pd.DataFrame,
        cols: Iterable[str]
) -> None:
    for c in cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce').fillna(0.0).astype(np.float64)

def _safe_matrix(
        df: pd.DataFrame,
        cols: list[str]
) -> np.ndarray:
    X = df[cols].replace([np.inf, -np.inf], 0.0).fillna(0.0)
    return X.astype(np.float64, copy=False).to_numpy()

def _rank01(scores:np.ndarray) -> np.ndarray:
    '''
    Превращает любой скор в [0..1] через percent-rank
    '''
    s = pd.Series(scores)
    return s.rank(method='average', pct=True).astype(float).to_numpy()


# ===============
# Public API
# ===============

def score_global_hbos_cpod(
        df: pd.DataFrame,
        *,
        config: GlobalHBOSCpodConfig = GlobalHBOSCpodConfig(),
        base_features: Optional[list[str]] = None,
        svd_prefix: str = 'purpose_svd',
) -> pd.DataFrame:
    '''
    Возвращает txn_id -> глобальные скоры:
    - hbos_raw, hbos_rank
    - copod_raw, copod_rank
    - global_raw (avg), global_rank (avg ranks)
    '''
    if 'txn_id' not in df.columns:
        raise ValueError('Input df must contain "txn_id" column')
    
    df0 = df.copy()

    if base_features is None:
        base_features = BASE_GLOBAL_FEATURES

    svd_cols = _find_svd_cols(df0, prefix=svd_prefix)
    feat_cols = list(base_features) + svd_cols

    # Гарантируем колонки 
    _ensure_cols_inplace(df0, feat_cols, 0.0)

    # Флаги -> float
    flag_cols = ["round_large_amount", "is_weekend", "is_month_end", "purpose_stopword_high"]
    _to_float_inplace(df0, flag_cols)

    # ключевые числовые
    _to_float_inplace(df0, feat_cols)

    # лон-фичи для хвостов (опционально)
    if config.add_log_features:
        # amount
        df0["log_amount"] = np.log1p(np.abs(df0["amount"].astype(np.float64)))
        # интервалы
        if "days_since_last_txn_debit" in df0.columns:
            df0["log_days_since_last_debit"] = np.log1p(df0["days_since_last_txn_debit"].clip(lower=0))
        else:
            df0["log_days_since_last_debit"] = 0.0

        if "days_since_last_txn_credit" in df0.columns:
            df0["log_days_since_last_credit"] = np.log1p(df0["days_since_last_txn_credit"].clip(lower=0))
        else:
            df0["log_days_since_last_credit"] = 0.0

        feat_cols = feat_cols + ["log_amount", "log_days_since_last_debit", "log_days_since_last_credit"]
    
    X = _safe_matrix(df0, feat_cols)

    if config.use_scaler:
        scaler = StandardScaler()
        X = scaler.fit_transform(X)

    # fit на сэмпле, если необходимо

    X_fit = X
    if config.fit_sample_size is not None and X.shape[0] > config.fit_sample_size:
        rng = np.random.default_rng(config.random_state)
        idx = rng.choice(X.shape[0], size=config.fit_sample_size, replace=False)
        X_fit = X[idx]
    
    # --- HBOS ---

    hbos = HBOS(contamination=config.contamination)
    hbos.fit(X_fit)
    hbos_raw = hbos.decision_function(X) # выше = аномальнее

    # --- COPOD ---
    copod = COPOD(contamination=config.contamination)
    copod.fit(X_fit)
    copod_raw = copod.decision_function(X)


    hbos_rank = _rank01(hbos_raw)
    copod_rank = _rank01(copod_raw)

    # Интегральный скор:
    # - raw можно усреднить (но у разных моделей шкала может отличаться)
    # - поэтому лучше интегрировать через ranks
    global_rank = 0.5 * hbos_rank + 0.5 * copod_rank
    global_raw = 0.5 * hbos_raw + 0.5 * copod_raw

    out = pd.DataFrame({
        "txn_id": df0["txn_id"].values,
        "hbos_raw": hbos_raw,
        "hbos_rank": hbos_rank,
        "copod_raw": copod_raw,
        "copod_rank": copod_rank,
        "global_behavior_raw": global_raw,
        "global_behavior_rank": global_rank,
    })

    return out

