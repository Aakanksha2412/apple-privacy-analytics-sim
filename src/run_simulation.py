import numpy as np
from datetime import datetime
from src.config import SimConfig
from src.simulate.generate_events import generate_population, generate_events
from src.utils.io import write_parquet

def main():
    cfg = SimConfig()
    rng = np.random.default_rng(cfg.seed)

    pop = generate_population(cfg.n_devices, rng)
    start = datetime(2025, 1, 1)

    events = generate_events(
        pop=pop,
        start=start,
        days=cfg.days,
        rng=rng,
        regression_day=cfg.regression_day,
        regression_os=cfg.regression_os,
        regression_app=cfg.regression_app,
        regression_tier=cfg.regression_device_tier,
    )

    write_parquet(pop, "data/device_population.parquet")
    write_parquet(events, "data/events.parquet")

    print(f"Generated {len(pop):,} devices")
    print(f"Generated {len(events):,} events")

if __name__ == "__main__":
    main()
