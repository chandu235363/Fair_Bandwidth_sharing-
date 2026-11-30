"""Convert one official 4G/LTE bandwidth log to the demo's CSV format."""

import csv
import sys
from pathlib import Path


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python convert_lte_log.py path\\to\\report_car_0001.log")
    source = Path(sys.argv[1])
    out = Path(__file__).resolve().parent / "bandwidth_trace.csv"
    rates = []
    for line in source.read_text(encoding="utf-8", errors="replace").splitlines():
        fields = line.split()
        if len(fields) < 6:
            continue
        try:
            received_bytes = float(fields[4])
            elapsed_ms = float(fields[5])
        except ValueError:
            continue
        if received_bytes > 0 and elapsed_ms > 0:
            # bytes / milliseconds -> Mbps
            rates.append(received_bytes * 8.0 / (elapsed_ms * 1000.0))
    if len(rates) < 30:
        raise SystemExit(f"Only found {len(rates)} valid measurements; check the log file.")
    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["bandwidth_mbps"])
        writer.writerows([[f"{rate:.6f}"] for rate in rates])
    print(f"Converted {len(rates)} measurements to {out}")


if __name__ == "__main__":
    main()
