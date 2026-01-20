import pandas as pd
import numpy as np


def compute_device_day_metrics(events: pd.DataFrame) -> pd.DataFrame:
    """
    Convert raw events into per-device per-day metrics.
    """

    e = events.copy()
    e["event_time"] = pd.to_datetime(e["event_time"])
    e["date"] = e["event_time"].dt.date

    # -----------------------
    # Sessions per device/day
    # -----------------------
    sessions = (
        e[e["event_type"] == "app_open"]
        .groupby(
            ["date", "device_id", "os_version", "device_tier", "region"]
        )
        .agg(sessions=("session_id", "nunique"))
        .reset_index()
    )

    # -----------------------
    # Crashes per device/day
    # -----------------------
    crashes = (
        e[e["event_type"] == "crash"]
        .groupby(["date", "device_id"])
        .size()
        .rename("crashes")
        .reset_index()
    )

    # -----------------------
    # Latency p95 per device/day
    # -----------------------
    latency = (
        e[e["event_type"] == "latency"]
        .groupby(["date", "device_id"])["value"]
        .quantile(0.95)
        .rename("latency_p95_ms")
        .reset_index()
    )

    # -----------------------
    # Merge all metrics
    # -----------------------
    out = (
        sessions.merge(crashes, on=["date", "device_id"], how="left")
        .merge(latency, on=["date", "device_id"], how="left")
    )

    out["crashes"] = out["crashes"].fillna(0).astype(int)

    out["crash_rate_per_1k_sessions"] = np.where(
        out["sessions"] > 0,
        (out["crashes"] / out["sessions"]) * 1000.0,
        0.0,
    )

    return out
