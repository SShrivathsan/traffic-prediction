"""Reproduce the whole project: data -> preprocessing -> all models -> analyses.

Run:  python scripts/run_all.py            (about 20-30 minutes in total)
      python scripts/run_all.py --from train_boosting_libs   (resume from a step)
"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STEPS = [
    ("download_data", ROOT / "src" / "download_data.py"),
    ("preprocess_data", ROOT / "scripts" / "preprocess_data.py"),
    ("train_baselines", ROOT / "scripts" / "train_baselines.py"),
    ("train_pca", ROOT / "scripts" / "train_pca.py"),
    ("train_decision_tree", ROOT / "scripts" / "train_decision_tree.py"),
    ("train_random_forest", ROOT / "scripts" / "train_random_forest.py"),
    ("train_boosting_sklearn", ROOT / "scripts" / "train_boosting_sklearn.py"),
    ("train_boosting_libs", ROOT / "scripts" / "train_boosting_libs.py"),
    ("explain", ROOT / "scripts" / "explain.py"),
    ("analysis_errors", ROOT / "scripts" / "analysis_errors.py"),
    ("analysis_visualization", ROOT / "scripts" / "analysis_visualization.py"),
]

names = [n for n, _ in STEPS]
start = 0
if "--from" in sys.argv:
    start = names.index(sys.argv[sys.argv.index("--from") + 1])

raw = ROOT / "data" / "raw" / "metro_interstate_traffic_volume.csv"
for name, path in STEPS[start:]:
    if name == "download_data" and raw.exists():
        print(f"\n### {name}: raw data already present, skipping")
        continue
    print(f"\n### {name}\n")
    t0 = time.perf_counter()
    result = subprocess.run([sys.executable, str(path)], cwd=ROOT)
    if result.returncode != 0:
        sys.exit(f"\nStep '{name}' failed. Fix it, then resume with: python scripts/run_all.py --from {name}")
    print(f"### {name} finished in {time.perf_counter() - t0:.0f} s")

print("\nAll steps finished. Start the app with: streamlit run app/app.py")
