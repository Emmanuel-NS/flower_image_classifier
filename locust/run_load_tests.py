"""Run Locust headless floods at several user levels and summarize latency."""

from __future__ import annotations

import csv
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "locust" / "results"
LOCUSTFILE = PROJECT_ROOT / "locust" / "locustfile.py"
HOST = __import__("os").getenv("API_URL", "http://localhost:8000")

# (users, spawn_rate, duration)
# Keep scenarios short enough for local CPU demos; increase duration for cloud runs.
SCENARIOS = [
    (10, 5, "45s"),
    (30, 10, "45s"),
    (50, 15, "45s"),
]


def run_scenario(users: int, spawn_rate: int, duration: str, tag: str) -> Path:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    prefix = RESULTS_DIR / tag
    cmd = [
        sys.executable,
        "-m",
        "locust",
        "-f",
        str(LOCUSTFILE),
        "--host",
        HOST,
        "--headless",
        "-u",
        str(users),
        "-r",
        str(spawn_rate),
        "-t",
        duration,
        "--csv",
        str(prefix),
        "--only-summary",
    ]
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=False)
    return Path(str(prefix) + "_stats.csv")


def _num(value, digits: int = 0) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if digits == 0:
        return str(int(round(number)))
    return f"{number:.{digits}f}"


def read_predict_stats(stats_csv: Path) -> dict:
    if not stats_csv.exists():
        return {}
    aggregated = {}
    with stats_csv.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("Name") == "/predict":
                return row
            if row.get("Name") == "Aggregated" or row.get("Type") == "Aggregated":
                aggregated = row
    return aggregated


def main() -> None:
    containers = __import__("os").getenv("CONTAINER_COUNT", "1")
    summary_path = RESULTS_DIR / f"summary_containers_{containers}.md"
    lines = [
        f"# Locust flood results (containers={containers})",
        "",
        f"Host: `{HOST}`",
        f"Generated: {time.strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "| Users | Requests | Failures | Avg (ms) | Median (ms) | P95 (ms) | Max (ms) | RPS |",
        "|------:|---------:|---------:|---------:|------------:|---------:|---------:|----:|",
    ]

    for users, rate, duration in SCENARIOS:
        tag = f"c{containers}_u{users}"
        stats_csv = run_scenario(users, rate, duration, tag)
        row = read_predict_stats(stats_csv)
        if not row:
            lines.append(f"| {users} | - | - | - | - | - | - | - |")
            continue
        lines.append(
            "| {users} | {reqs} | {fails} | {avg} | {med} | {p95} | {mx} | {rps} |".format(
                users=users,
                reqs=row.get("Request Count", row.get("Requests", "")),
                fails=row.get("Failure Count", row.get("Failures", "")),
                avg=_num(row.get("Average Response Time", "")),
                med=_num(row.get("Median Response Time", "")),
                p95=_num(row.get("95%", "")),
                mx=_num(row.get("Max Response Time", "")),
                rps=_num(row.get("Requests/s", ""), digits=2),
            )
        )
        time.sleep(2)

    summary_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {summary_path}")


if __name__ == "__main__":
    main()
