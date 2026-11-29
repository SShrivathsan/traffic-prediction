"""Clean the raw data, build features and save the chronological splits.

Same steps as notebooks/02_preprocessing.ipynb, as a script (used by run_all.py).

Run:  python scripts/preprocess_data.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
import preprocess as pp  # noqa: E402

if not pp.RAW_FILE.exists():
    sys.exit("Raw data not found. Run: python src/download_data.py")

print("Cleaning...")
clean = pp.clean(pp.load_raw())
feat = pp.build_features(clean)
data = pp.model_ready(feat)
train, val, test = pp.split(data)

pp.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
for name, part in [("train", train), ("val", val), ("test", test)]:
    part.to_csv(pp.PROCESSED_DIR / f"{name}.csv", index_label="date_time")
    print(f"{name:>5}: {len(part):>6,} rows  {part.index.min()} -> {part.index.max()}")
clean.to_csv(pp.PROCESSED_DIR / "clean_hourly.csv", index_label="date_time")
print(f"Saved to {pp.PROCESSED_DIR}")
