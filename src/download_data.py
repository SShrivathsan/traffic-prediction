"""Download the Metro Interstate Traffic Volume dataset from UCI into data/raw/."""
from pathlib import Path

from ucimlrepo import fetch_ucirepo

OUT_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"
OUT_FILE = OUT_DIR / "metro_interstate_traffic_volume.csv"


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    print("Downloading from UCI (dataset id 492)...")
    dataset = fetch_ucirepo(id=492)
    df = dataset.data.original  # features + target in one table
    df.to_csv(OUT_FILE, index=False)

    print(f"Saved {len(df):,} rows to {OUT_FILE}")
    print(f"Columns: {list(df.columns)}")
    print(f"Unique timestamps: {df['date_time'].nunique():,}")


if __name__ == "__main__":
    main()
