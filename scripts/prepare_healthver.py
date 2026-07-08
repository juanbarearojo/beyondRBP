"""Convert HealthVer CSV splits into ANTRAG JSONL format."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


SPLITS = {
    "train": "healthver_train.csv",
    "dev": "healthver_dev.csv",
    "test": "healthver_test.csv",
}


def normalize_healthver_label(label: object) -> str:
    text = str(label or "").strip().upper()
    if text.startswith("SUPPORT"):
        return "SUPPORT"
    if text.startswith("REFUTE"):
        return "REFUTE"
    if text == "NEUTRAL":
        return "NEUTRAL"
    raise ValueError(f"Unknown HealthVer label: {label!r}")


def convert_row(row: dict) -> dict:
    evidence = str(row.get("evidence", "") or "").strip()
    return {
        "id": str(row.get("id", "") or "").strip(),
        "claim": str(row.get("claim", "") or "").strip(),
        "label": normalize_healthver_label(row.get("label")),
        "evidence": evidence,
        "doc_associated": [evidence] if evidence else [],
        "topic_ip": str(row.get("topic_ip", "") or "").strip(),
        "question": str(row.get("question", "") or "").strip(),
    }


def convert_split(input_path: Path, output_path: Path) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with input_path.open("r", encoding="utf-8-sig", newline="") as src, output_path.open(
        "w", encoding="utf-8"
    ) as dst:
        reader = csv.DictReader(src)
        required = {"id", "evidence", "claim", "label"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{input_path} is missing columns: {sorted(missing)}")
        for row in reader:
            dst.write(json.dumps(convert_row(row), ensure_ascii=False) + "\n")
            count += 1
    return count


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare HealthVer CSV files as JSONL.")
    parser.add_argument(
        "--input-dir",
        default=str(ROOT / "data" / "fact_checking" / "HealthVer"),
        help="Directory containing healthver_train/dev/test.csv.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "data" / "fact_checking" / "HealthVer" / "processed"),
        help="Directory where train/dev/test.jsonl will be written.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    for split, filename in SPLITS.items():
        input_path = input_dir / filename
        output_path = output_dir / f"{split}.jsonl"
        count = convert_split(input_path, output_path)
        print(f"[ok] {split}: {count} rows -> {output_path}")


if __name__ == "__main__":
    main()
