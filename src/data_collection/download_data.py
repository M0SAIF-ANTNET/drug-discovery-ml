"""Phase 2a - download real bioactivity measurements from the ChEMBL API.

Usage:
    python -m src.data_collection.download_data            # start or resume
    python -m src.data_collection.download_data --fresh    # start over

The public ChEMBL API is slow for bulk pulls, so this script writes every page
to disk as it arrives. If the run is interrupted (network hiccup, timeout,
closed laptop) simply run it again: it resumes from the last row already saved
instead of re-downloading 26k records from scratch.

Nothing is fabricated. If the API is unreachable the script fails loudly
rather than writing an empty or partial-looking dataset.

ChEMBL REST docs: https://www.ebi.ac.uk/chembl/api/data/docs
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
import requests

from src.config import ensure_parent, load_config, resolve

CHEMBL_ACTIVITY_URL = "https://www.ebi.ac.uk/chembl/api/data/activity.json"

KEEP_COLUMNS: List[str] = [
    "molecule_chembl_id",
    "canonical_smiles",
    "standard_type",
    "standard_relation",
    "standard_value",
    "standard_units",
    "pchembl_value",
    "target_chembl_id",
    "target_pref_name",
    "assay_chembl_id",
    "document_chembl_id",
]


def fetch_page(params: Dict[str, Any], timeout: int = 90, retries: int = 5) -> Dict[str, Any]:
    """Fetch one page of results, retrying with exponential backoff."""
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            response = requests.get(CHEMBL_ACTIVITY_URL, params=params, timeout=timeout)
            response.raise_for_status()
            return response.json()
        except (requests.RequestException, ValueError) as exc:
            last_error = exc
            if attempt == retries:
                break
            wait = min(30, 2 ** attempt)
            print(f"\n  request failed ({type(exc).__name__}); retrying in {wait}s", file=sys.stderr)
            time.sleep(wait)
    raise RuntimeError(f"ChEMBL API request failed after {retries} attempts: {last_error}")


def download_activities(
    target_chembl_id: str,
    standard_type: str,
    out_path: Path,
    page_size: int = 1000,
    max_records: int | None = None,
    fresh: bool = False,
) -> int:
    """Download activity records, resuming from whatever is already on disk."""
    if fresh and out_path.exists():
        out_path.unlink()

    offset = 0
    if out_path.exists() and out_path.stat().st_size > 0:
        existing = pd.read_csv(out_path, low_memory=False)
        offset = len(existing)
        print(f"  resuming after {offset} already-downloaded records")

    base_params: Dict[str, Any] = {
        "target_chembl_id": target_chembl_id,
        "standard_type": standard_type,
        "limit": page_size,
    }

    total_count: int | None = None
    downloaded_this_run = 0

    while True:
        payload = fetch_page(dict(base_params, offset=offset))

        page_meta = payload.get("page_meta", {})
        if total_count is None:
            total_count = int(page_meta.get("total_count") or 0)
            print(f"  API reports {total_count} {standard_type} records for {target_chembl_id}")
            if offset >= total_count:
                print("  nothing left to download")
                break

        activities = payload.get("activities") or []
        if not activities:
            break

        frame = pd.DataFrame(activities)
        for column in KEEP_COLUMNS:
            if column not in frame.columns:
                frame[column] = pd.NA
        frame = frame[KEEP_COLUMNS]

        header_needed = not out_path.exists() or out_path.stat().st_size == 0
        frame.to_csv(out_path, mode="a", header=header_needed, index=False)

        offset += len(activities)
        downloaded_this_run += len(activities)
        print(f"  {offset}/{total_count} records saved", end="\r", flush=True)

        if max_records is not None and downloaded_this_run >= max_records:
            break
        if total_count is not None and offset >= total_count:
            break
        time.sleep(0.15)

    print()
    final = len(pd.read_csv(out_path, low_memory=False)) if out_path.exists() else 0
    if final == 0:
        raise RuntimeError(
            f"No activity records downloaded for {target_chembl_id} / {standard_type}. "
            "Check the target identifier and the network connection."
        )
    return final


def main() -> int:
    parser = argparse.ArgumentParser(description="Download ChEMBL bioactivity data.")
    parser.add_argument("--config", default=None, help="path to configs/config.yaml")
    parser.add_argument("--max-records", type=int, default=None, help="cap for a quick test run")
    parser.add_argument("--fresh", action="store_true", help="ignore any existing file and start over")
    args = parser.parse_args()

    config = load_config(args.config)
    data_cfg = config["data"]

    output_path = ensure_parent(resolve(data_cfg["raw_path"]))
    print(f"Downloading {data_cfg['standard_type']} for {data_cfg['target_chembl_id']} "
          f"({data_cfg['target_name']})")

    configured_cap = data_cfg.get("max_records")
    cap = args.max_records if args.max_records is not None else configured_cap

    total = download_activities(
        target_chembl_id=data_cfg["target_chembl_id"],
        standard_type=data_cfg["standard_type"],
        out_path=output_path,
        page_size=int(data_cfg.get("page_size", 1000)),
        max_records=int(cap) if cap is not None else None,
        fresh=args.fresh,
    )
    print(f"Raw dataset: {total} records -> {output_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
