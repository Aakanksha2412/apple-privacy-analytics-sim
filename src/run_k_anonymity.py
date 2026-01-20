from src.config import SimConfig
from src.utils.io import read_parquet, write_parquet
from src.privacy.k_anonymity import apply_k_anonymity


def main():
    cfg = SimConfig()

    raw = read_parquet("data/agg_raw.parquet")
    anon = apply_k_anonymity(raw, cfg.k_min)

    write_parquet(anon, "data/agg_raw_k_anon.parquet")

    print(
        f"Cohorts before: {len(raw):,}\n"
        f"Cohorts after k-anonymity (k={cfg.k_min}): {len(anon):,}"
    )


if __name__ == "__main__":
    main()
