import pandas as pd


def aggregate_daily(device_day: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    """
    Aggregate device-day metrics into cohort-day metrics.
    Example cohorts: date x os_version x device_tier x region
    """

    g = (
        device_day.groupby(group_cols)
        .agg(
            device_count=("device_id", "nunique"),
            sessions=("sessions", "sum"),
            crashes=("crashes", "sum"),
            latency_p95_ms=("latency_p95_ms", "median"),  # robust summary
        )
        .reset_index()
    )

    g["crash_rate_per_1k_sessions"] = (g["crashes"] / g["sessions"]) * 1000.0
    return g
