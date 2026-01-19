import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from .schemas import APPS, REGIONS, DEVICE_TIERS, OS_VERSIONS

def generate_population(n_devices: int, rng: np.random.Generator) -> pd.DataFrame:
    return pd.DataFrame({
        "device_id": np.arange(n_devices, dtype=np.int64),
        "region": rng.choice(REGIONS, size=n_devices, p=[0.45, 0.35, 0.20]),
        "device_tier": rng.choice(DEVICE_TIERS, size=n_devices, p=[0.30, 0.50, 0.20]),
        "os_version": rng.choice(OS_VERSIONS, size=n_devices, p=[0.30, 0.40, 0.30]),
    })

def generate_events(
    pop: pd.DataFrame,
    start: datetime,
    days: int,
    rng: np.random.Generator,
    regression_day: int,
    regression_os: str,
    regression_app: str,
    regression_tier: str,
) -> pd.DataFrame:
    rows = []
    session_id = 0

    for d in range(days):
        day_start = start + timedelta(days=d)
        weekend = day_start.weekday() >= 5
        base_sessions = 1.8 if weekend else 1.4

        sessions_per_device = rng.poisson(lam=base_sessions, size=len(pop))

        for idx, n_sess in enumerate(sessions_per_device):
            if n_sess == 0:
                continue

            device = pop.iloc[idx]
            for _ in range(n_sess):
                session_id += 1
                app = rng.choice(APPS, p=[0.30, 0.25, 0.25, 0.20])

                t = day_start + timedelta(minutes=int(rng.integers(0, 24 * 60)))
                rows.append((
                    t, device.device_id, device.os_version,
                    device.device_tier, device.region,
                    app, "app_open", session_id, np.nan
                ))

                # feature / search actions
                n_actions = int(rng.integers(1, 6))
                for _ in range(n_actions):
                    t2 = t + timedelta(seconds=int(rng.integers(5, 900)))
                    et = "feature_use" if rng.random() < 0.65 else "search"
                    rows.append((
                        t2, device.device_id, device.os_version,
                        device.device_tier, device.region,
                        app, et, session_id, np.nan
                    ))

                # latency event (ms)
                latency = float(np.clip(rng.normal(loc=220, scale=60), 50, 2000))
                if (
                    d >= regression_day
                    and device.os_version == regression_os
                    and app == regression_app
                    and device.device_tier == regression_tier
                ):
                    latency *= 1.35

                rows.append((
                    t + timedelta(seconds=2),
                    device.device_id, device.os_version,
                    device.device_tier, device.region,
                    app, "latency", session_id, latency
                ))

                # battery delta
                battery = float(np.clip(rng.normal(loc=0.18, scale=0.07), 0.01, 1.0))
                rows.append((
                    t + timedelta(seconds=3),
                    device.device_id, device.os_version,
                    device.device_tier, device.region,
                    app, "battery", session_id, battery
                ))

                # crash (rare)
                crash_p = 0.003
                if (
                    d >= regression_day
                    and device.os_version == regression_os
                    and app == regression_app
                    and device.device_tier == regression_tier
                ):
                    crash_p *= 2.8

                if rng.random() < crash_p:
                    rows.append((
                        t + timedelta(seconds=10),
                        device.device_id, device.os_version,
                        device.device_tier, device.region,
                        app, "crash", session_id, np.nan
                    ))

    df = pd.DataFrame(
        rows,
        columns=[
            "event_time",
            "device_id",
            "os_version",
            "device_tier",
            "region",
            "app",
            "event_type",
            "session_id",
            "value",
        ],
    )
    return df.sort_values("event_time").reset_index(drop=True)
