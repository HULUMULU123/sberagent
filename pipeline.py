import pandas as pd

from ml_scores.layers.individual_iforest import add_individual_iforest_scores
from ml_scores.layers.global_hvow_cpod import score_global_hbos_cpod

def score_all(
        df_features: pd.DataFrame
) -> pd.DataFrame:
    out = df_features.copy()

    out = add_individual_iforest_scores(out)

    g = score_global_hbos_cpod(out)
    out = out.merge(g, on='txn_id', how='left')

    return out