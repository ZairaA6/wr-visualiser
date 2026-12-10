"""
Checks that run over a Session and report events.

Each check is a function:  check_xxx(session) -> list[Event]
To add a new check, write a function like the ones below and add it to CHECKS.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd

# Inverter fault codes, from dbc/inverter.dbc
FAULT_NAMES = {
    1: "overvoltage", 2: "undervoltage", 3: "DRV error (transistor/driver)",
    4: "abs overcurrent", 5: "controller overtemp", 6: "motor overtemp",
    7: "sensor wire fault", 8: "sensor general fault", 9: "CAN command error",
    10: "analog input error",
}

# Only "error" events make a session go red in the summary
ERROR, WARN, INFO = "error", "warn", "info"


@dataclass
class Event:
    session: int
    time_s: float        # when it started
    duration_s: float
    check: str           # which check found it
    severity: str        # error / warn / info
    detail: str          # human readable


# ---------------------------------------------------------------------------
# Helpers

def episodes(series, condition, merge_gap=0.2):
    """
    Find the stretches of time where condition(series) is true.
    Returns a list of (start_s, end_s). Stretches closer together than
    merge_gap seconds are joined, so one wobbly event isn't reported 20 times.
    """
    t = series.index.to_numpy()
    on = condition(series.to_numpy())
    if not on.any():
        return []
    # Find where it switches on and off
    edges = np.diff(on.astype(int))
    starts = list(t[1:][edges == 1])
    ends = list(t[1:][edges == -1])
    if on[0]:
        starts.insert(0, t[0])
    if on[-1]:
        ends.append(t[-1])

    merged = []
    for s, e in zip(starts, ends):
        if merged and s - merged[-1][1] < merge_gap:
            merged[-1] = (merged[-1][0], e)
        else:
            merged.append((s, e))
    return merged


def has(session, *names):
    """True if the session logged all these channels. Different logger configs
    log different channels, so every check must ask before using one."""
    return all(n in session.channels for n in names)


def value_at(session, name, time_s):
    """Value of a channel at a given time (nearest earlier sample)."""
    if name not in session.channels:
        return float("nan")
    s = session.channels[name]
    i = max(np.searchsorted(s.index.to_numpy(), time_s, side="right") - 1, 0)
    return s.iloc[i]


def context(session, time_s, before=0.03):
    """Short description of what the car was doing just before time_s."""
    t = time_s - before
    return (f"iq {value_at(session, 'Actual_FOC_iq', t):.0f} A, "
            f"id {value_at(session, 'Actual_FOC_id', t):.0f} A, "
            f"{value_at(session, 'GPS Speed', t):.0f} km/h, "
            f"{value_at(session, 'Actual_InputVolt', t):.0f} V")


# ---------------------------------------------------------------------------
# Checks

def check_inverter_faults(s):
    events = []
    if not has(s, "Actual_FaultCode"):
        return events
    fc = s.channels["Actual_FaultCode"]
    end_of_log = fc.index[-1]
    for code in sorted(set(fc.to_numpy().astype(int)) - {0}):
        for start, end in episodes(fc, lambda v, c=code: v.astype(int) == c):
            name = FAULT_NAMES.get(code, "unknown")
            severity = ERROR
            note = ""
            # Undervoltage right at the end is normally just HV being switched off
            if code == 2 and end_of_log - end < 1.0:
                severity, note = INFO, " (end of log, probably HV off)"
            events.append(Event(s.info["number"], start, end - start, "inverter_fault",
                                severity, f"fault {code} {name}{note}. Before: {context(s, start)}"))
    return events


def check_control_mode(s):
    # 2 = normal current control. Anything else is worth a look.
    events = []
    if not has(s, "ControlMode"):
        return events
    cm = s.channels["ControlMode"]
    for start, end in episodes(cm, lambda v: v != 2):
        mode = int(value_at(s, "ControlMode", start + 1e-6))
        label = {3: "current brake", 7: "no mode"}.get(mode, "not in DBC")
        events.append(Event(s.info["number"], start, end - start, "control_mode", WARN,
                            f"ControlMode {mode} ({label})"))
    return events


def check_vcu_flags(s):
    # VCU_LOG flags: 1 = error (these are the instant flags, before the timers)
    flags = {
        "APPS_PLAUSIBILITY": ("APPS sensors disagree >10%", WARN),
        "APPS_DISCONNECT": ("APPS disconnected", ERROR),
        "BRAKE_PLAUSIBILITY": ("brake + throttle >25% (cut after 500 ms)", WARN),
        "BRAKE_DISCONNECT": ("both BPS disconnected", ERROR),
    }
    events = []
    for ch, (text, sev) in flags.items():
        if ch not in s.channels:
            continue
        for start, end in episodes(s.channels[ch], lambda v: v > 0.5):
            events.append(Event(s.info["number"], start, end - start, "vcu_flag", sev, text))

    # VCU state 0 = Error (firmware enum TSStates)
    if not has(s, "VCU_STATE"):
        return events
    for start, end in episodes(s.channels["VCU_STATE"], lambda v: v == 0):
        events.append(Event(s.info["number"], start, end - start, "vcu_flag", ERROR, "VCU in Error state"))
    return events


def check_inverter_limits(s):
    # Inverter derating flags. Drive_enable_limit is left out: it is just
    # "drive not enabled", which is normal when stopped.
    limits = ["Power_limit", "DC_current_limit", "IGBT_temp_limit", "IGBT_accel_limit",
              "Input_voltage_limit", "Motor_temp_limit", "Motor_accel_limit",
              "Capacitor_temp_limit", "RPM_max_limit", "RPM_min_limit"]
    events = []
    for ch in limits:
        if ch not in s.channels:
            continue
        for start, end in episodes(s.channels[ch], lambda v: v > 0.5):
            events.append(Event(s.info["number"], start, end - start, "inverter_limit", INFO,
                                f"{ch} active. Before: {context(s, start)}"))
    return events


def check_zero_command_oscillation(s, min_speed=10, min_std=15, window_s=0.3):
    # iq bouncing around while the VCU asks for ~0 A (what your screenshot showed)
    if not has(s, "Actual_FOC_iq", "TargetIq", "GPS Speed"):
        return []
    f = s.frame(["Actual_FOC_iq", "TargetIq", "GPS Speed"], rate_hz=100)
    win = int(window_s * 100)
    iq = f["Actual_FOC_iq"]
    # Take out the slow trend first (a rolling median follows a smooth ramp-down
    # exactly), so only the fast back-and-forth is left. Otherwise every normal
    # lift-off ramp from 300 A to 0 would look like an oscillation.
    fast_part = iq - iq.rolling(15, center=True).median()
    wobble = fast_part.rolling(win, center=True).std()
    bad = (f["TargetIq"].abs() < 5) & (f["GPS Speed"] > min_speed) & (wobble > min_std)
    events = []
    for start, end in episodes(bad, lambda v: v, merge_gap=0.5):
        if end - start < window_s:
            continue
        peak = wobble.loc[start:end].max()
        events.append(Event(s.info["number"], start, end - start, "iq_oscillation", WARN,
                            f"iq oscillating at ~0 A command (fast part std {peak:.0f} A)"))
    return events


# Channels the checks use. If any are missing, say so instead of silently skipping.
EXPECTED = ["Actual_FaultCode", "ControlMode", "VCU_STATE", "Actual_FOC_iq", "Actual_FOC_id",
            "TargetIq", "GPS Speed", "Actual_InputVolt", "APPS_PLAUSIBILITY", "BRAKE_PLAUSIBILITY"]


def check_missing_channels(s):
    missing = [n for n in EXPECTED if n not in s.channels]
    if not missing:
        return []
    return [Event(s.info["number"], 0.0, 0.0, "missing_channels", WARN,
                  "not logged, some checks skipped: " + ", ".join(missing))]


CHECKS = [
    check_missing_channels,
    check_inverter_faults,
    check_control_mode,
    check_vcu_flags,
    check_inverter_limits,
    check_zero_command_oscillation,
]


def run_checks(session):
    events = []
    for check in CHECKS:
        events += check(session)
    return sorted(events, key=lambda e: e.time_s)


def session_summary(session, events):
    """One row per session for the overview table."""
    ch = session.channels
    nan = pd.Series([float("nan")])
    iq = ch.get("Actual_FOC_iq", nan)
    fc = ch.get("Actual_FaultCode", pd.Series([0.0]))
    errors = [e for e in events if e.severity == ERROR]
    return {
        "session": session.info["number"],
        "time": session.info["time"],
        "comment": session.info["comment"],
        "length_s": round(max(c.index[-1] for c in ch.values()), 0),
        "laps": int((session.laps["lap_type"] == "full").sum()),
        "max_speed_kmh": round(ch.get("GPS Speed", nan).max(), 0),
        "max_iq_A": round(iq.max(), 0),
        "fault_codes": ",".join(str(c) for c in sorted(set(fc.astype(int)) - {0})) or "-",
        "n_fault4": sum(1 for e in events if e.detail.startswith("fault 4 ")),
        "status": "ERROR" if errors else ("check" if any(e.severity == WARN for e in events) else "ok"),
    }