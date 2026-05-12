#!/usr/bin/env bash
set -euo pipefail

if [[ -n "${POSIXLY_CORRECT:-}" || -z "${BASH_VERSION:-}" ]]; then
    echo "Run this script with bash, not sh: bash data/download_data.sh" >&2
    exit 1
fi

ROOT_DIR="${ROOT_DIR:-$(cd "$(dirname "$0")/.." && pwd)/data/raw}"
ESCI_REPO_DIR="${ESCI_REPO_DIR:-$ROOT_DIR/esci-data}"
REVIEW_DIR="${REVIEW_DIR:-$ROOT_DIR/amazon-reviews-2023}"
REVIEW_CONFIGS="${REVIEW_CONFIGS:-Appliances,Health_and_Personal_Care}"

mkdir -p "$ROOT_DIR" "$REVIEW_DIR"

if ! command -v python3 >/dev/null 2>&1; then
	echo "python3 is required to download data" >&2
	exit 1
fi

download_esci() {
	local esci_output="$ESCI_REPO_DIR"
	mkdir -p "$esci_output"

	ESCI_DIR="$esci_output" python3 - <<'PY'
import os
import shutil
from pathlib import Path
from urllib.request import urlopen

output_dir = Path(os.environ["ESCI_DIR"])
output_dir.mkdir(parents=True, exist_ok=True)

files = [
    (
        "https://media.githubusercontent.com/media/amazon-science/esci-data/main/shopping_queries_dataset/shopping_queries_dataset_examples.parquet",
        "shopping_queries_dataset_examples.parquet",
    ),
    (
        "https://media.githubusercontent.com/media/amazon-science/esci-data/main/shopping_queries_dataset/shopping_queries_dataset_products.parquet",
        "shopping_queries_dataset_products.parquet",
    ),
    (
        "https://raw.githubusercontent.com/amazon-science/esci-data/main/shopping_queries_dataset/shopping_queries_dataset_sources.csv",
        "shopping_queries_dataset_sources.csv",
    ),
]

def download_file(url: str, output_path: Path) -> None:
    if output_path.exists() and output_path.stat().st_size > 1000:
        print(f"skipping existing {output_path}")
        return
    with urlopen(url) as response, output_path.open("wb") as handle:
        shutil.copyfileobj(response, handle)
    print(f"saved {output_path}")

for url, filename in files:
    output_path = output_dir / filename
    download_file(url, output_path)
PY
}

download_reviews() {
	local review_configs_csv="$1"

    REVIEW_DIR="$REVIEW_DIR" REVIEW_CONFIGS="$review_configs_csv" python3 - <<'PY'
import os
import shutil
from pathlib import Path
from urllib.request import urlopen

output_root = Path(os.environ["REVIEW_DIR"])
configs = [config.strip() for config in os.environ["REVIEW_CONFIGS"].split(',') if config.strip()]

output_root.mkdir(parents=True, exist_ok=True)

base_url = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main"


def download_file(url: str, output_path: Path) -> None:
    if output_path.exists() and output_path.stat().st_size > 0:
        print(f"skipping existing {output_path}")
        return
    with urlopen(url) as response, output_path.open("wb") as handle:
        shutil.copyfileobj(response, handle)
    print(f"saved {output_path}")

for config_name in configs:
    url = f"{base_url}/raw/review_categories/{config_name}.jsonl?download=true"
    output_path = output_root / f"{config_name}.jsonl"
    download_file(url, output_path)

    meta_url = f"{base_url}/raw/meta_categories/meta_{config_name}.jsonl?download=true"
    meta_output_path = output_root / f"meta_{config_name}.jsonl"
    download_file(meta_url, meta_output_path)
PY
}

download_esci
download_reviews "$REVIEW_CONFIGS"

cat <<EOF
Downloaded data into: $ROOT_DIR

ESCI queries into:     $ESCI_REPO_DIR
Amazon Reviews into:   $REVIEW_DIR

The training code reads recursively from data/raw, so you can point --data-dir at the repository root data/raw and it will find both sources.

Default review configs (1.2 GB):
	$REVIEW_CONFIGS

Other available categories (by size):
	Tiny (<100 MB):  Digital_Music, Gift_Cards, Magazine_Subscriptions
	Small (100-300 MB): Handmade_Products, Health_and_Personal_Care
	Medium (900 MB-2 GB): Amazon_Fashion, Appliances, Musical_Instruments, Software, Industrial_and_Scientific, Video_Games, Baby_Products
	Large (2-10 GB): CDs_and_Vinyl, Arts_Crafts_and_Sewing, Toys_and_Games, Office_Products, Grocery_and_Gourmet_Food, Patio_Lawn_and_Garden, Movies_and_TV, Pet_Supplies
	XL (10+ GB): Automotive, Sports_and_Outdoors, Cell_Phones_and_Accessories, Health_and_Household, Beauty_and_Personal_Care, Tools_and_Home_Improvement, Kindle_Store, Books, Electronics, Clothing_Shoes_and_Jewelry, Unknown, Home_and_Kitchen

Override with: REVIEW_CONFIGS=Electronics,All_Beauty bash data/download_data.sh
EOF
