"""Download the Online Shoppers Purchasing Intention dataset from the UCI repository.

Usage:
    uv run python download_data.py

The CSV is saved to data/online_shoppers_intention.csv.
Source: https://archive.ics.uci.edu/dataset/468 (CC BY 4.0)
"""

import urllib.request
import zipfile
from pathlib import Path

URL = (
    "https://archive.ics.uci.edu/static/public/468/"
    "online+shoppers+purchasing+intention+dataset.zip"
)
DATA_DIR = Path("data")
ZIP_PATH = DATA_DIR / "online_shoppers_intention.zip"
CSV_NAME = "online_shoppers_intention.csv"


def main() -> None:
    DATA_DIR.mkdir(exist_ok=True)

    print(f"Downloading {URL}")
    urllib.request.urlretrieve(URL, ZIP_PATH)

    with zipfile.ZipFile(ZIP_PATH) as zf:
        csv_files = [name for name in zf.namelist() if name.endswith(".csv")]
        if not csv_files:
            raise RuntimeError(f"No CSV file found in {ZIP_PATH}: {zf.namelist()}")
        # Read it all before writing: a damaged ZIP must not erase the CSV that is already there
        content = zf.read(csv_files[0])

    target = DATA_DIR / CSV_NAME
    target.write_bytes(content)
    ZIP_PATH.unlink()
    print(f"Saved {target}")


if __name__ == "__main__":
    main()
