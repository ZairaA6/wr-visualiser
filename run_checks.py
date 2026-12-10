"""
Run every check on a folder of .xrk files.

    python run_checks.py "path/to/CampusTesting2WRe5-20-11-2026"

Prints a summary table and the list of events, and saves both as CSV
next to the data so they can go in the testing doc.
"""

import sys
from pathlib import Path

import pandas as pd

from checks import run_checks, session_summary
from loader import load_session


def main(folder):
    folder = Path(folder)
    files = sorted(folder.glob("*.xrk"), key=lambda p: p.stem.split("_a_")[-1])
    if not files:
        print(f"No .xrk files in {folder}")
        return

    summaries, all_events = [], []
    for f in files:
        s = load_session(f)
        events = run_checks(s)
        summaries.append(session_summary(s, events))
        all_events += events
        print(f"  checked {s.info['number']}: {len(events)} events")

    summary = pd.DataFrame(summaries)
    events = pd.DataFrame([e.__dict__ for e in all_events])

    pd.set_option("display.width", 200, "display.max_colwidth", 90)
    print("\n=== Sessions ===")
    print(summary.to_string(index=False))
    if len(events):
        print("\n=== Errors and warnings ===")
        important = events[events.severity != "info"]
        print(important[["session", "time_s", "duration_s", "severity", "detail"]]
              .round({"time_s": 2, "duration_s": 2}).to_string(index=False))

    summary.to_csv(folder / "summary.csv", index=False)
    events.to_csv(folder / "events.csv", index=False)
    print(f"\nSaved summary.csv and events.csv in {folder}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else ".")
