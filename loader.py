"""
Load an AiM .xrk session into Python.

    from loader import load_session
    s = load_session("ben r_WRe5_B_Generic testing_a_0152.xrk")
    s.info                      # session number, date, comment...
    s.channels["Actual_FOC_iq"] # one channel at its own sample rate
    s.frame(["Actual_FOC_iq", "Actual_FaultCode"])  # several channels on one time axis
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
from libxrk import aim_xrk

# Channels that are states or codes, not measurements.
# When we line channels up on one time axis these must NOT be interpolated:
# halfway between fault code 0 and 4 is not fault code 2.
DISCRETE = {
    "Actual_FaultCode", "ControlMode", "VCU_STATE", "Drive_enable",
    "APPS_PLAUSIBILITY", "APPS_DISCONNECT", "BRAKE_PLAUSIBILITY",
    "BRAKE_DISCONNECT", "BRAKE_HARD", "REGEN_ACTIVE", "TC_ERROR",
    "Power_limit", "DC_current_limit", "Drive_enable_limit", "IGBT_temp_limit",
    "IGBT_accel_limit", "Input_voltage_limit", "Motor_temp_limit",
    "Motor_accel_limit", "Capacitor_temp_limit", "RPM_max_limit", "RPM_min_limit",
}

# Unit conversions applied on load: (unit in file) -> (new unit, factor)
UNIT_CONVERSIONS = {
    "m/s": ("km/h", 3.6),
}


@dataclass
class Session:
    info: dict                 # number, date, time, driver, comment, file
    laps: pd.DataFrame         # lap number, start/end in seconds
    channels: dict             # name -> pd.Series (index = time in s)
    units: dict = field(default_factory=dict)  # name -> unit string

    def rate_hz(self, name):
        """Average sample rate of a channel."""
        t = self.channels[name].index.to_numpy()
        return 1.0 / np.median(np.diff(t)) if len(t) > 1 else 0.0

    def frame(self, names, rate_hz=100.0):
        """
        Put several channels on one shared time axis so they can be compared
        row by row. Measurements are interpolated, codes/states hold their
        last value.
        """
        start = max(self.channels[n].index[0] for n in names)
        end = min(self.channels[n].index[-1] for n in names)
        t = np.arange(start, end, 1.0 / rate_hz)

        out = pd.DataFrame(index=pd.Index(t, name="time_s"))
        for n in names:
            s = self.channels[n]
            if n in DISCRETE:
                idx = np.searchsorted(s.index.to_numpy(), t, side="right") - 1
                out[n] = s.to_numpy()[np.clip(idx, 0, len(s) - 1)]
            else:
                out[n] = np.interp(t, s.index.to_numpy(), s.to_numpy())
        return out


def load_session(path):
    path = Path(path)
    log = aim_xrk(str(path))
    meta = log.metadata

    # Session number comes from the file name, e.g. "..._a_0152.xrk" -> 152
    m = re.search(r"_a_(\d+)", path.name)
    info = {
        "number": int(m.group(1)) if m else None,
        "date": meta.get("Log Date"),
        "time": meta.get("Log Time"),
        "driver": meta.get("Driver"),
        "vehicle": meta.get("Vehicle"),
        "comment": meta.get("Long Comment", ""),
        "file": path.name,
    }

    # Laps: libxrk gives milliseconds, we use seconds everywhere
    laps = log.laps.to_pandas()
    laps["start_s"] = laps["start_time"] / 1000.0
    laps["end_s"] = laps["end_time"] / 1000.0
    laps = laps[["num", "lap_type", "start_s", "end_s"]]

    channels, units = {}, {}
    for name, table in log.channels.items():
        t = table.column(0).to_numpy().astype(float) / 1000.0   # ms -> s
        v = table.column(1).to_numpy().astype(float)
        unit = (table.schema.field(1).metadata or {}).get(b"units", b"").decode()

        if unit in UNIT_CONVERSIONS:
            unit, factor = UNIT_CONVERSIONS[unit]
            v = v * factor

        channels[name] = pd.Series(v, index=pd.Index(t, name="time_s"), name=name)
        units[name] = unit

    return Session(info=info, laps=laps, channels=channels, units=units)
