"""Rebuild the frozen sanitized Astana CSV without publishing raw listing data.

Only the exact SHA-256-pinned author raw snapshot is accepted. This command never
downloads data, overwrites the shipped baseline, or prints raw fields/URLs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
NUMERIC = ["area_m2", "rooms", "floor", "total_floors", "year_built"]
MODEL_FIELDS = NUMERIC + ["district", "building_type", "condition"]
OUTPUT_COLUMNS = ["id", "source_row_id", "group_id", "city", "district", "area_m2", "rooms", "floor", "total_floors",
                  "year_built", "building_type", "condition", "price_kzt"]


def sha256(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def group_fingerprint(row) -> str:
    # This exact mixed numeric representation preserves the original frozen IDs.
    # It predates integer formatting in the output CSV; do not normalize it away.
    values = [float(row["area_m2"]), int(row["rooms"]), float(row["floor"]), float(row["total_floors"]),
              int(row["year_built"]), str(row["district"]), str(row["building_type"]), str(row["condition"])]
    encoded = json.dumps(values, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return "group-" + sha256(encoded)[:20]


def prepare(raw_path: Path, output_path: Path) -> dict:
    metadata = json.loads((HERE / "metadata.json").read_text(encoding="utf-8"))
    raw_path, output_path = raw_path.resolve(), output_path.resolve()
    report_path = output_path.with_suffix(".verification.json")
    if output_path == (HERE / "data.csv").resolve() or output_path == raw_path:
        raise ValueError("Output must be a new file, separate from source and shipped baseline")
    if output_path.exists() or report_path.exists():
        raise ValueError("Output or verification file already exists; choose a new output path")
    input_hash = sha256(raw_path.read_bytes())
    if input_hash != metadata["raw_sha256"]:
        raise ValueError("Raw source checksum mismatch; no output was written")
    if metadata.get("filters_frozen_before_split") is not True:
        raise ValueError("Frozen-filter evidence is missing")

    # Source file is pinned before parsing. Do not expose full raw rows in logs.
    raw = pd.read_csv(raw_path)
    if len(raw) != metadata["raw_rows"]:
        raise ValueError("Unexpected source row count")
    required = {"url", "title", "price", "Площадь", "Год постройки", "Город", "Тип дома", "Состояние квартиры"}
    if not required.issubset(raw.columns):
        raise ValueError("Unexpected raw schema")
    price_text = raw["price"].astype(str).str.strip()
    floors = raw["title"].astype(str).str.extract(r"(\d+)/(\d+)\s+этаж")
    rooms = pd.to_numeric(raw["title"].astype(str).str.extract(r"(\d+)-комнатная", expand=False), errors="coerce")
    area_text = raw["Площадь"].astype(str).str.extract(r"(\d+(?:[.,]\d+)?)", expand=False)
    frame = pd.DataFrame({
        "id": raw["url"].astype(str).map(lambda value: "listing-" + sha256(value.encode("utf-8"))[:20]),
        "source_row_id": [f"turarr-v1-{i + 1:05d}" for i in range(len(raw))],
        "city": "Астана",
        "district": raw["Город"].fillna("Астана").astype(str).str.strip(),
        "area_m2": pd.to_numeric(area_text.str.replace(",", ".", regex=False), errors="coerce"),
        "rooms": rooms,
        "floor": pd.to_numeric(floors[0], errors="coerce"),
        "total_floors": pd.to_numeric(floors[1], errors="coerce"),
        "year_built": pd.to_numeric(raw["Год постройки"], errors="coerce"),
        "building_type": raw["Тип дома"].fillna("Не указано").astype(str).str.strip(),
        "condition": raw["Состояние квартиры"].fillna("Не указано").astype(str).str.strip(),
        "price_kzt": pd.to_numeric(price_text.str.replace(r"\D", "", regex=True), errors="coerce"),
    })
    stages = []

    def apply_filter(mask):
        nonlocal frame
        index = len(stages)
        expected = metadata["filter_stages"][index]
        before = len(frame)
        frame = frame.loc[mask].copy()
        actual = {"rule": expected["rule"], "input_rows": before,
                  "excluded_rows": before - len(frame), "retained_rows": len(frame)}
        if actual != expected:
            raise ValueError(f"Frozen filter stage {index + 1} count mismatch; no output was written")
        stages.append(actual)

    apply_filter(~price_text.str.lower().str.startswith("от"))
    apply_filter(np.isfinite(frame[NUMERIC + ["price_kzt"]].to_numpy(dtype=float)).all(axis=1))
    apply_filter(frame["price_kzt"].between(1_000_000, 1_000_000_000))
    apply_filter(frame["area_m2"].between(10, 500))
    apply_filter(frame["rooms"].between(1, 10) & (frame["rooms"] % 1 == 0))
    apply_filter(frame["floor"].between(1, 60) & frame["total_floors"].between(1, 70)
                 & (frame["floor"] % 1 == 0) & (frame["total_floors"] % 1 == 0) & (frame["floor"] <= frame["total_floors"]))
    apply_filter(frame["year_built"].between(1900, 2026) & (frame["year_built"] % 1 == 0))
    apply_filter(~frame.duplicated(subset=["id"], keep="first"))
    apply_filter(~frame.duplicated(subset=MODEL_FIELDS + ["price_kzt"], keep="first"))
    if len(stages) != len(metadata["filter_stages"]):
        raise ValueError("Frozen filter sequence is incomplete")

    frame["group_id"] = frame.apply(group_fingerprint, axis=1)
    frame = frame[OUTPUT_COLUMNS]
    if len(frame) != metadata["retained_rows"] or frame["group_id"].nunique() != metadata["group_count"]:
        raise ValueError("Final row/group count mismatch")
    if frame["district"].value_counts().to_dict() != metadata["district_categories"]:
        raise ValueError("District categories differ from the frozen source restoration")
    for column in ("rooms", "floor", "total_floors", "year_built", "price_kzt"):
        frame[column] = frame[column].astype("int64")
    # Preserve float area text (including .0) while all count/year/price columns
    # are integer text. This is the byte-level format of the frozen baseline.
    output_bytes = frame.to_csv(index=False, lineterminator="\n").encode("utf-8")
    output_hash = sha256(output_bytes)
    matches = output_hash == metadata["sanitized_sha256"]
    report = {"raw_sha256": input_hash, "raw_rows": len(raw), "retained_rows": len(frame),
              "group_count": int(frame["group_id"].nunique()), "filter_stages": stages,
              "output_sha256": output_hash, "expected_sanitized_sha256": metadata["sanitized_sha256"],
              "byte_identical_to_frozen_baseline": matches,
              "output_columns": OUTPUT_COLUMNS, "raw_sensitive_columns_exported": False,
              "serialization": "UTF-8 without BOM, LF line endings, float64 area including .0, integer count/year/price columns",
              "group_serialization": "SHA256 first20 of compact UTF-8 JSON list [float area,int rooms,float floor,float total_floors,int year,district,building_type,condition]",
              "source_row_numbering": "one-based original raw row order, turarr-v1-00001 format",
              "runtime": {"pandas": pd.__version__, "numpy": np.__version__},
              "script_sha256": sha256(Path(__file__).read_bytes())}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    # Exclusive creation protects previous reproduction evidence and the baseline.
    with output_path.open("xb") as file:
        file.write(output_bytes)
    with report_path.open("x", encoding="utf-8", newline="\n") as file:
        file.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True, help="Local exact author raw CSV; never included in the public application bundle")
    parser.add_argument("--output", type=Path, required=True, help="New sanitized CSV path; existing files and shipped baseline are refused")
    args = parser.parse_args()
    try:
        report = prepare(args.raw, args.output)
    except (ValueError, OSError, KeyError) as error:
        # Fixed stage descriptions contain no raw source values or credentials.
        print(f"Preparation refused: {error}", file=sys.stderr)
        raise SystemExit(1) from None
    print(json.dumps({key: report[key] for key in ("raw_rows", "retained_rows", "group_count", "output_sha256", "byte_identical_to_frozen_baseline")}, indent=2))
    raise SystemExit(0 if report["byte_identical_to_frozen_baseline"] else 2)
