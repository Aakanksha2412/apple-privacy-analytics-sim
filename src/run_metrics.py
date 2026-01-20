from src.utils.io import read_parquet, write_parquet
from src.metrics.device_metrics import compute_device_day_metrics


def main():
    events = read_parquet("data/events.parquet")

    device_day = compute_device_day_metrics(events)

    write_parquet(device_day, "data/device_day_metrics.parquet")

    print(f"Generated {len(device_day):,} device-day metric rows")


if __name__ == "__main__":
    main()
