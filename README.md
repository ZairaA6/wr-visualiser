# wr-data-tools

Checks AiM .xrk logs from the car and flags anything that needs a look
(inverter faults, VCU plausibility flags, inverter limits, iq oscillation).

## Setup
    pip install -r requirements.txt

## Use
Dashboard:

    streamlit run app.py

Then type the folder with the .xrk files into the sidebar (or drag the files in).
The folder box only shows when running on your own computer; on the hosted
site everyone drags their files in, and each person's uploads are kept separate.

## Built-in test days
Everything in `data/` shows up in the "Test day" list for everyone. To add a day,
make a folder named `YYYY-MM-DD Name` (e.g. `data/2026-11-26 Bicester 1`), put the
.xrk files in it, then commit and push. People can still drag in their own files;
those only show up for them.

The **Channel explorer** tab plots any logged channels over any time range.

Command line (prints a table and saves summary.csv / events.csv in the folder):

    python run_checks.py "path/to/folder"

## Files
- `loader.py` – opens an .xrk and gives back a Session (info, laps, channels)
- `checks.py` – the checks. To add one, write a function `check_xxx(session)`
  that returns a list of Events and add it to `CHECKS`
- `run_checks.py` – runs all checks on a folder from the command line
- `app.py` – the Streamlit dashboard
