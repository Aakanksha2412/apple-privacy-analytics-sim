from dataclasses import dataclass


@dataclass(frozen=True)
class SimConfig:
    n_devices: int = 50000
    days: int = 21
    seed: int = 42

    # Privacy
    k_min: int = 100
    epsilon_total: float = 4.0

    # Regression injection
    regression_day: int = 8
    regression_os: str = "17.4"
    regression_app: str = "Maps"
    regression_device_tier: str = "low"
