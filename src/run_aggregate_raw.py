from src.utils.io import read_parquet, write_parquet
from src.metrics.aggregates import aggregate_daily


def main():
    device_day = read_parquet("data/device_day_metrics.parquet")

    # Apple-style: cohort health view
    group_cols = ["date", "os_version", "device_tier", "region"]

    agg = aggregate_daily(device_day, group_cols=group_cols)
    write_parquet(agg, "data/agg_raw.parquet")

    print(f"Wrote {len(agg):,} cohort-day rows to data/agg_raw.parquet")


if __name__ == "__main__":
    main()
