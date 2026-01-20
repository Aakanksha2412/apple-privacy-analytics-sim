import pandas as pd


def apply_k_anonymity(
    df: pd.DataFrame,
    k_min: int,
) -> pd.DataFrame:
    """
    Enforce k-anonymity on cohort aggregates.
    Any cohort with < k devices is removed.
    """

    return df[df["device_count"] >= k_min].copy()
