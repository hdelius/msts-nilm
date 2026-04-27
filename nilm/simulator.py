"""
Simulates aggregate power measurements from a Siemens 7KM2112-0BA00-2AA0
(SENTRON PAC2200) at 1 Hz via Modbus polling.

Returns:
  df          — DataFrame with columns [timestamp, P_W, Q_VAr, S_VA, PF]
  ground_truth — list of event dicts {idx, timestamp, device, state, dP, dQ}
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
from signatures import APPLIANCES, STANDBY_P, STANDBY_Q


def simulate_household(duration_s: int = 3600, fs: int = 1, seed: int = 42):
    rng = np.random.default_rng(seed)
    n   = duration_s * fs

    schedule = _make_schedule(duration_s, rng)
    P, Q     = _build_signal(schedule, n, fs, rng)

    timestamps = pd.date_range(
        "2024-01-01 08:00:00", periods=n, freq=f"{int(1000 // fs)}ms"
    )
    S  = np.sqrt(P**2 + Q**2)
    PF = np.where(S > 1.0, P / S, 1.0)

    df = pd.DataFrame({"timestamp": timestamps,
                       "P_W": P, "Q_VAr": Q, "S_VA": S, "PF": PF})

    ground_truth = []
    for t_s, device, state in schedule:
        idx  = min(int(t_s * fs), n - 1)
        sig  = APPLIANCES[device]
        sign = 1 if state == "ON" else -1
        ground_truth.append({
            "idx":       idx,
            "timestamp": timestamps[idx],
            "device":    device,
            "state":     state,
            "dP":        sign * sig["P"],
            "dQ":        sign * sig["Q"],
        })
    ground_truth.sort(key=lambda x: x["idx"])
    return df, ground_truth


# ---------------------------------------------------------------------------

def _make_schedule(duration_s: int, rng) -> list:
    events = []

    # Refrigerator: cycles throughout the recording
    t = int(rng.integers(0, 120))
    while t < duration_s - 300:
        on_dur  = int(rng.integers(300, 601))
        off_dur = int(rng.integers(300, 601))
        if t + on_dur < duration_s:
            events += [(t, "Kühlschrank", "ON"), (t + on_dur, "Kühlschrank", "OFF")]
        t += on_dur + off_dur

    # Short-use appliances — each has ~75 % chance of being used
    for device in ["Wasserkocher", "Mikrowelle", "Haartrockner",
                   "Kaffeemaschine", "Toaster"]:
        if rng.random() < 0.75:
            sig    = APPLIANCES[device]
            n_use  = int(rng.integers(1, 3))
            t_low  = min(60, duration_s // 6)
            t_high = max(t_low + 1, duration_s // 3)
            t      = int(rng.integers(t_low, t_high))
            for _ in range(n_use):
                dur = int(rng.integers(sig["min_on_s"],
                                       max(sig["min_on_s"] + 1,
                                           min(sig["max_on_s"] + 1, duration_s - t))))
                if t + dur + 30 < duration_s:
                    events += [(t, device, "ON"), (t + dur, device, "OFF")]
                    t += dur + int(rng.integers(60, max(61, duration_s // 6)))
                if t >= duration_s:
                    break

    # Long-running appliances — each has ~70 % chance
    for device in ["Fernseher", "Laptop"]:
        if rng.random() < 0.70:
            sig     = APPLIANCES[device]
            t_high  = max(1, duration_s // 4)
            t       = int(rng.integers(0, t_high))
            max_dur = min(sig["max_on_s"], duration_s - t - 60)
            if max_dur > sig["min_on_s"]:
                dur = int(rng.integers(sig["min_on_s"], max_dur + 1))
                events += [(t, device, "ON"), (t + dur, device, "OFF")]

    # Heavy appliances — each has ~40 % chance
    for device in ["Waschmaschine", "Geschirrspüler"]:
        if rng.random() < 0.40:
            sig     = APPLIANCES[device]
            t_high  = max(1, duration_s // 3)
            t       = int(rng.integers(0, t_high))
            max_dur = min(sig["max_on_s"], duration_s - t - 60)
            if max_dur > sig["min_on_s"]:
                dur = int(rng.integers(sig["min_on_s"], max_dur + 1))
                events += [(t, device, "ON"), (t + dur, device, "OFF")]

    return sorted(events, key=lambda x: x[0])


def _build_signal(schedule: list, n: int, fs: int, rng) -> tuple:
    P = np.full(n, float(STANDBY_P))
    Q = np.full(n, float(STANDBY_Q))

    for t_s, device, state in schedule:
        idx  = min(int(t_s * fs), n - 1)
        sig  = APPLIANCES[device]
        sign = 1 if state == "ON" else -1
        P[idx:] += sign * sig["P"]
        Q[idx:] += sign * sig["Q"]

    # PAC2200 noise model: ±0.5 % of reading + noise floor
    P += rng.normal(0, np.maximum(np.abs(P) * 0.005, 8.0))
    Q += rng.normal(0, np.maximum(np.abs(Q) * 0.005, 5.0))
    return P, Q
