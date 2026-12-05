"""Read, validate and version the supplied historical observations."""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from datetime import date
from decimal import Decimal, InvalidOperation
from pathlib import Path
from tempfile import TemporaryDirectory

COLUMNS = ("date", "open", "high", "low", "close", "volume")


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_bars(rows):
    """Validate a complete chronological sequence before building transitions."""
    if not rows:
        raise ValueError("No NVDA bars")
    seen = set()
    previous = None
    for position, row in enumerate(rows, 1):
        try:
            try:
                day = date.fromisoformat(row["date"])
            except (TypeError, ValueError) as exc:
                raise ValueError("expected a valid YYYY-MM-DD date") from exc
            if day.isoformat() != row["date"]:
                raise ValueError("expected YYYY-MM-DD")
            if day in seen:
                raise ValueError("duplicate date")
            if previous is not None and day < previous:
                raise ValueError("dates must be in ascending order")
            open_, high, low, close = (row[name] for name in COLUMNS[1:5])
            if not all(
                type(value) in (int, float) and math.isfinite(value) and value > 0
                for value in (open_, high, low, close)
            ):
                raise ValueError("OHLC prices must be finite positive numbers")
            if not (low <= open_ <= high and low <= close <= high):
                raise ValueError("OHLC values violate low/high bounds")
            volume = row["volume"]
            if type(volume) is not int or volume < 0:
                raise ValueError("volume must be a nonnegative integer")
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f"NVDA bar {position}: {exc}") from exc
        seen.add(day)
        previous = day
    return rows


def read_bars(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        columns = reader.fieldnames or []
        if len(columns) != len(set(columns)) or set(columns) not in (
            set(COLUMNS), set(COLUMNS) | {"Name"}
        ):
            raise ValueError(f"Unexpected CSV schema: {columns}")
        bars = []
        empty_fields = Counter()
        row_count = 0
        first_date = last_date = None
        for row_count, row in enumerate(reader, 1):
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f"CSV row {row_count}: wrong number of fields")
            empty_fields.update(key for key, value in row.items() if not value.strip())
            first_date = row["date"] if first_date is None else min(first_date, row["date"])
            last_date = row["date"] if last_date is None else max(last_date, row["date"])
            if "Name" in columns and row["Name"] != "NVDA":
                continue
            try:
                volume = Decimal(row["volume"])
                if not volume.is_finite() or volume != volume.to_integral_value() or volume < 0:
                    raise ValueError("volume must be a nonnegative integer")
                bars.append({
                    "date": row["date"],
                    **{key: float(row[key]) for key in COLUMNS[1:5]},
                    "volume": int(volume),
                })
            except (InvalidOperation, OverflowError, ValueError) as exc:
                raise ValueError(f"CSV row {row_count}: {exc}") from exc
    validate_bars(bars)
    return bars, {
        "source_file": Path(path).name,
        "source_columns": columns,
        "source_blank_fields": dict(empty_fields),
        "source_rows": row_count,
        "source_first_date": first_date,
        "source_last_date": last_date,
        "source_bytes": Path(path).stat().st_size,
        "source_sha256": sha256(path),
        "nvda_rows": len(bars),
        "nvda_first_date": bars[0]["date"],
        "nvda_last_date": bars[-1]["date"],
        "excluded_rows": row_count - len(bars),
        "zero_volume_rows": sum(bar["volume"] == 0 for bar in bars),
        "invalid_nvda_rows": 0,
    }


def prepare_snapshots(source, output):
    bars, report = read_bars(source)
    output.mkdir(parents=True, exist_ok=True)
    report["snapshots"] = {}
    for name, rows in (("initial", bars[: len(bars) * 3 // 4]), ("changed", bars)):
        path = output / f"{name}.csv"
        with TemporaryDirectory(dir=output) as scratch:
            temporary = Path(scratch) / path.name
            with temporary.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=COLUMNS, lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            temporary.replace(path)
        report["snapshots"][name] = {
            "path": path.as_posix(), "sha256": sha256(path), "rows": len(rows),
            "first_date": rows[0]["date"], "last_date": rows[-1]["date"],
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--output", type=Path, default=Path("data"))
    args = parser.parse_args()
    print(json.dumps(prepare_snapshots(args.source, args.output), indent=2))
