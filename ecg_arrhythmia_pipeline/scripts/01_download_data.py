#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

import wfdb

ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"

MITDB_RECORDS = [
    "100", "101", "103", "105", "106", "108", "109", "111", "112", "113",
    "114", "115", "116", "117", "118", "119", "121", "122", "123", "124",
    "200", "201", "202", "203", "205", "207", "208", "209", "210", "212",
    "213", "214", "215", "217", "219", "220", "221", "222", "223", "228",
    "230", "231", "232", "233", "234",
]
AFDB_RECORDS = [
    "04015", "04043", "04048", "04126", "04746", "04908", "04936", "05091",
    "05121", "05261", "06426", "06453", "06995", "07162", "07859", "07879",
    "07910", "08215", "08219", "08378", "08405", "08434", "08455",
]


def ensure_dirs() -> None:
    (RAW_DIR / "mitdb").mkdir(parents=True, exist_ok=True)
    (RAW_DIR / "afdb").mkdir(parents=True, exist_ok=True)


def record_present(target_dir: Path, record: str) -> bool:
    return (target_dir / f"{record}.hea").exists()


def download_database(db_name: str, records: list[str], target_dir: Path) -> tuple[int, int]:
    downloaded = 0
    skipped = 0
    print(f"\nDownloading {db_name} into {target_dir}")
    for record in records:
        if record_present(target_dir, record):
            skipped += 1
            print(f"[SKIP] {db_name}/{record} already exists")
            continue
        try:
            wfdb.dl_database(db_name, str(target_dir), records=[record])
            downloaded += 1
            print(f"[ OK ] {db_name}/{record} downloaded")
        except Exception as exc:  # pragma: no cover - network dependent
            print(f"[FAIL] {db_name}/{record}: {exc}")
    return downloaded, skipped


def main() -> int:
    ensure_dirs()
    mit_downloaded, mit_skipped = download_database("mitdb", MITDB_RECORDS, RAW_DIR / "mitdb")
    af_downloaded, af_skipped = download_database("afdb", AFDB_RECORDS, RAW_DIR / "afdb")
    print("\nSummary")
    print(f"{'Database':<10} {'Downloaded':>10} {'Skipped':>10} {'Total':>10}")
    print(f"{'mitdb':<10} {mit_downloaded:>10} {mit_skipped:>10} {len(MITDB_RECORDS):>10}")
    print(f"{'afdb':<10} {af_downloaded:>10} {af_skipped:>10} {len(AFDB_RECORDS):>10}")
    missing = [record for record in MITDB_RECORDS if not record_present(RAW_DIR / 'mitdb', record)]
    missing += [record for record in AFDB_RECORDS if not record_present(RAW_DIR / 'afdb', record)]
    if missing:
        print(f"\nWARNING: {len(missing)} records are still missing.")
        return 1
    print("\nPASS: all requested records are present.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
