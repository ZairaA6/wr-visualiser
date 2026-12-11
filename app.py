"""
Warwick Racing session dashboard.

    streamlit run app.py

Point it at a folder of .xrk files (or drag them in). It runs every check from
checks.py and shows which sessions need a look, then lets you zoom in on any event.
"""

import shutil
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

from checks import run_checks, session_summary
from loader import DISCRETE, load_session

HERE = Path(__file__).parent
DATA = HERE / "data"   # built-in test days, one folder each (only added by pushing to the repo)

st.set_page_config(page_title="WR session checker", page_icon=str(HERE / "assets" / "wr_logo.png"),
                   layout="wide")
st.logo(str(HERE / "assets" / "wr_logo.png"), size="large")

# One colour per channel, used in every plot so people learn them
COLOURS = {
    "iq": "#1f77b4", "id": "#9467bd", "target": "#ff7f0e",
    "fault": "#d62728", "mode": "#7f7f7f",
    "apps": "#2ca02c", "bps": "#8c564b", "speed": "#17becf",
}
STATUS_COLOURS = {"ERROR": "#f8d7da", "check": "#fff3cd", "ok": "#d4edda"}
CHANNEL_COLOURS = {
    "Actual_FOC_iq": COLOURS["iq"], "Actual_FOC_id": COLOURS["id"], "TargetIq": COLOURS["target"],
    "Actual_FaultCode": COLOURS["fault"], "ControlMode": COLOURS["mode"],
    "APPS1_PCT": COLOURS["apps"], "BPS1_PCT": COLOURS["bps"], "GPS Speed": COLOURS["speed"],
}
MAX_POINTS = 20_000   # per channel sent to the browser in the channel explorer


# ---------------------------------------------------------------------------
# Loading (cached, so clicking around doesn't reload files every time)

# A big log takes ~70 MB once loaded but only ~0.5 s to load, so only keep a few
# in memory (the free host has ~1 GB). Shared by everyone using the site.
@st.cache_resource(show_spinner=False, max_entries=8, ttl=3600)
def get_session(path, mtime):
    # mtime is only here so the cache refreshes if a file changes
    return load_session(path)


# Check results are small, so keep them: each test day is only checked once per server
@st.cache_data(show_spinner=False, max_entries=30)
def check_folder(paths_and_mtimes):
    summaries, events = [], []
    for path, _ in paths_and_mtimes:
        s = load_session(path)
        ev = run_checks(s)
        summaries.append(session_summary(s, ev))
        events += [e.__dict__ | {"path": path} for e in ev]
    return pd.DataFrame(summaries), pd.DataFrame(events)


def running_locally():
    """True when opened on this computer (streamlit run), False on the hosted site."""
    host = st.context.headers.get("Host", "")
    return host.startswith(("localhost", "127.0.0.1"))


def upload_dir():
    """Each person (browser tab) gets their own folder, so uploads never mix."""
    if "upload_dir" not in st.session_state:
        root = Path(tempfile.gettempdir())
        for old in root.glob("wr_uploads_*"):          # tidy up folders older than a day
            if time.time() - old.stat().st_mtime > 24 * 3600:
                shutil.rmtree(old, ignore_errors=True)
        st.session_state.upload_dir = Path(tempfile.mkdtemp(prefix="wr_uploads_"))
    return st.session_state.upload_dir


def test_days():
    """Built-in data: one folder per test day in data/, named 'YYYY-MM-DD Name'."""
    if not DATA.is_dir():
        return []
    days = [d for d in DATA.iterdir() if d.is_dir() and any(d.glob("*.xrk"))]
    return sorted(days, key=lambda d: d.name, reverse=True)   # newest first


def day_label(name):
    """'2026-11-26 Bicester 1' -> 'Bicester 1 · 26 Nov 2026'"""
    date, _, rest = name.partition(" ")
    try:
        d = pd.Timestamp(date)
    except ValueError:
        return name
    return f"{rest} · {d.day} {d:%b %Y}"


def find_files():
    """Sidebar: pick a test day, or add your own files (they show up as an extra option)."""
    sources = {}
    picker = st.sidebar.container()   # filled in last, but shown at the top

    st.sidebar.header("Add your own")
    uploads = st.sidebar.file_uploader("Drag .xrk files here", type=["xrk"],
                                       accept_multiple_files=True)
    if uploads:
        tmp = upload_dir()
        for u in uploads:
            (tmp / u.name).write_bytes(u.getbuffer())
        sources["Your uploads"] = [tmp / u.name for u in uploads]
    if running_locally():
        folder = st.sidebar.text_input("...or a folder on this computer",
                                       placeholder=r"C:\...\CampusTesting2")
        if folder and Path(folder).is_dir():
            sources["Your folder"] = list(Path(folder).glob("*.xrk"))
        elif folder:
            st.sidebar.error("Folder not found")

    for d in test_days():
        sources[day_label(d.name)] = list(d.glob("*.xrk"))

    if not sources:
        return "", []
    # Your own files are listed first, so adding some switches to them straight away
    choice = picker.radio("Test day", list(sources))
    files = sorted(sources[choice], key=lambda p: p.stem.split("_a_")[-1])
    return choice, files


# ---------------------------------------------------------------------------
# Plots

def overview_plot(s, events):
    """Whole session: iq and speed, with a line at every error/warning."""
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                        row_heights=[0.65, 0.35])
    for name, label, colour, row in [("Actual_FOC_iq", "iq (A)", COLOURS["iq"], 1),
                                     ("GPS Speed", "speed (km/h)", COLOURS["speed"], 2)]:
        if name not in s.channels:
            continue  # not logged in this session
        c = s.channels[name]
        fig.add_trace(go.Scattergl(x=c.index, y=c.values, name=label,
                                   line=dict(color=colour, width=1)), row, 1)
    for _, e in events.iterrows():
        if e.severity == "info":
            continue
        colour = "#d62728" if e.severity == "error" else "#e6a700"
        fig.add_vline(x=e.time_s, line=dict(color=colour, width=1, dash="dot"))
    fig.update_layout(height=380, margin=dict(l=60, r=10, t=10, b=10),
                      legend=dict(orientation="h", y=1.08))
    fig.update_xaxes(title_text="time (s)", row=2, col=1)
    return fig


def event_plot(s, t, before=1.0, after=1.5):
    """Zoomed view around one event."""
    names = ["Actual_FOC_iq", "Actual_FOC_id", "TargetIq", "Actual_FaultCode",
             "ControlMode", "APPS1_PCT", "BPS1_PCT", "GPS Speed"]
    fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                        row_heights=[0.45, 0.18, 0.2, 0.17],
                        subplot_titles=["Currents (A)", "Fault code / control mode",
                                        "Pedals (%)", "Speed (km/h)"])

    def add(name, row, label, colour, shape="linear"):
        if name not in s.channels:
            return  # not logged in this session
        c = s.channels[name].loc[t - before:t + after]
        y = -c.values if name == "TargetIq" else c.values   # TargetIq is logged with the opposite sign
        fig.add_trace(go.Scatter(x=c.index, y=y, name=label, mode="lines",
                                 line=dict(color=colour, width=1.5, shape=shape)), row, 1)

    add("Actual_FOC_iq", 1, "iq", COLOURS["iq"])
    add("Actual_FOC_id", 1, "id", COLOURS["id"])
    add("TargetIq", 1, "target iq", COLOURS["target"])
    add("Actual_FaultCode", 2, "fault code", COLOURS["fault"], shape="hv")
    add("ControlMode", 2, "control mode", COLOURS["mode"], shape="hv")
    add("APPS1_PCT", 3, "APPS1", COLOURS["apps"])
    add("BPS1_PCT", 3, "BPS1", COLOURS["bps"])
    add("GPS Speed", 4, "speed", COLOURS["speed"])

    fig.add_vline(x=t, line=dict(color="black", width=1, dash="dash"))
    fig.update_layout(height=650, margin=dict(l=60, r=10, t=30, b=10),
                      legend=dict(orientation="h", y=1.06), hovermode="x unified")
    fig.update_xaxes(title_text="time (s)", row=4, col=1)
    return fig


def thin(c, max_points=MAX_POINTS):
    """
    Cut a long channel down to about max_points for plotting. Keeps the min and
    max of every slice, so short spikes (faults, oscillation) never disappear.
    """
    if len(c) <= max_points:
        return c
    v = c.to_numpy()
    step = int(np.ceil(len(v) / (max_points // 2)))
    m = len(v) // step * step
    blocks = v[:m].reshape(-1, step)
    base = np.arange(blocks.shape[0]) * step
    hi = base + np.argmax(np.where(np.isnan(blocks), -np.inf, blocks), axis=1)
    lo = base + np.argmin(np.where(np.isnan(blocks), np.inf, blocks), axis=1)
    keep = np.unique(np.concatenate([hi, lo, np.arange(m, len(v))]))
    return c.iloc[keep]


def channel_plot(s, names, t0, t1):
    """Any channels the user picks, one row each, sharing the time axis."""
    fig = make_subplots(rows=len(names), cols=1, shared_xaxes=True, vertical_spacing=0.015)
    for row, name in enumerate(names, 1):
        c = thin(s.channels[name].loc[t0:t1])
        unit = s.units.get(name, "")
        fig.add_trace(go.Scattergl(
            x=c.index, y=c.values, name=name, mode="lines",
            line=dict(width=1.2, color=CHANNEL_COLOURS.get(name),
                      shape="hv" if name in DISCRETE else "linear")), row, 1)
        fig.update_yaxes(title_text=f"{name}<br>({unit})" if unit else name,
                         title_font_size=11, row=row, col=1)
    fig.update_layout(height=max(320, 160 * len(names)), showlegend=False,
                      hovermode="x unified", margin=dict(l=90, r=10, t=10, b=10))
    fig.update_xaxes(title_text="time (s)", row=len(names), col=1)
    return fig


# ---------------------------------------------------------------------------
# Page

st.title("Session checker")
day, files = find_files()
if day:
    st.subheader(day)
if not files:
    st.info("No sessions loaded. Add .xrk files on the left.")
    st.stop()

with st.spinner(f"Checking {len(files)} sessions..."):
    summary, events = check_folder(tuple((str(f), f.stat().st_mtime) for f in files))

# ---- Overview of the whole day
n_err = (summary.status == "ERROR").sum()
c1, c2, c3 = st.columns(3)
c1.metric("Sessions", len(summary))
c2.metric("Sessions with errors", int(n_err))
c3.metric("Fault 4s", int(summary.n_fault4.sum()))

st.dataframe(
    summary.style.apply(lambda r: [f"background-color: {STATUS_COLOURS[r.status]}"] * len(r), axis=1),
    hide_index=True, width="stretch",
)

# ---- One session
st.header("Session detail")
labels = {f"{r.session} · {r.time} · {r.comment} · {r.status}": r.session for r in summary.itertuples()}
choice = st.selectbox("Session", list(labels), index=int(summary.status.eq("ERROR").idxmax()) if n_err else 0)
num = labels[choice]

path = next(str(f) for f in files if f"_a_{num:04d}" in f.name)
s = get_session(path, Path(path).stat().st_mtime)
sev = events[events.session == num] if len(events) else events

st.plotly_chart(overview_plot(s, sev), width="stretch")

tab_events, tab_channels = st.tabs(["Events", "Channel explorer"])

with tab_events:
    shown = sev[sev.severity != "info"] if len(sev) else sev
    if not len(shown):
        st.success("No errors or warnings in this session.")
    else:
        table = shown[["time_s", "duration_s", "severity", "detail"]].round(2).reset_index(drop=True)
        st.dataframe(table, hide_index=True, width="stretch")

        pick = st.selectbox("Zoom in on event", range(len(table)),
                            format_func=lambda i: f"{table.time_s[i]:.2f} s  {table.detail[i][:70]}")
        st.plotly_chart(event_plot(s, float(table.time_s[pick])), width="stretch")

with tab_channels:
    all_names = sorted(s.channels, key=str.lower)
    # Keep the same picks when switching session (dropping any this session didn't log)
    previous = st.session_state.get("explorer_last",
                                    ["Actual_FOC_iq", "Actual_FaultCode", "APPS1_PCT", "GPS Speed"])
    names = st.multiselect(f"Channels ({len(all_names)} logged)", all_names,
                           default=[n for n in previous if n in s.channels],
                           key=f"explorer_channels_{num}")
    st.session_state.explorer_last = names
    starts = [s.channels[n].index[0] for n in all_names if len(s.channels[n])]
    ends = [s.channels[n].index[-1] for n in all_names if len(s.channels[n])]
    if not names:
        st.info("Pick one or more channels to plot.")
    elif not starts:
        st.warning("This session has no channel data.")
    else:
        lo, hi = float(min(starts)), float(max(ends))
        t0, t1 = st.slider("Time range (s)", lo, hi, (lo, hi), step=0.1,
                           key=f"explorer_range_{num}")
        st.caption("Drag on a plot to zoom; double-click to reset. "
                   "Narrow the time range above to see every sample.")
        st.plotly_chart(channel_plot(s, names, t0, t1), width="stretch")