import numpy as np
from src.config import SimConfig
from src.utils.io import read_parquet, write_parquet
from src.privacy.budget import PrivacyBudget
from src.privacy.differential_privacy import dp_count, dp_rate


def main():
    cfg = SimConfig()
    rng = np.random.default_rng(cfg.seed)

    df = read_parquet("data/agg_raw_k_anon.parquet")

    budget = PrivacyBudget(cfg.epsilon_total)

    eps = 1.0  # per-metric spend

    # ----------------------------
    # Private counts
    # ----------------------------
    budget.spend(eps * 2)

    df["sessions_dp"] = df["sessions"].apply(
        lambda x: dp_count(x, eps, 1.0, rng)
    )

    df["crashes_dp"] = df["crashes"].apply(
        lambda x: dp_count(x, eps, 1.0, rng)
    )

    # ----------------------------
    # Private crash rate
    # ----------------------------
    budget.spend(eps)

    df["crash_rate_dp"] = [
        dp_rate(c, s, eps, rng) * 1000.0
        for c, s in zip(df["crashes"], df["sessions"])
    ]

    # ----------------------------
    # Latency noise (bounded)
    # ----------------------------
    budget.spend(eps)

    df["latency_p95_dp"] = (
        df["latency_p95_ms"]
        + rng.laplace(0.0, 15.0, size=len(df))
    )

    write_parquet(df, "data/agg_private.parquet")

    print(
        f"Privacy aggregation complete.\n"
        f"Epsilon used: {budget.epsilon_used} / {budget.epsilon_total}"
    )


if __name__ == "__main__":
    main()
