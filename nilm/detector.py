"""
Core NILM pipeline:
  1. detect_events   — edge detection via pre/post window median comparison
  2. classify_events — nearest-neighbour matching in (ΔP, ΔQ) space
  3. build_timeline  — convert event list → per-device boolean arrays
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from signatures import APPLIANCES


def detect_events(df, threshold_P: float = 40.0, min_gap_s: int = 5) -> list:
    """
    Detect step-change events in the aggregate power signal.

    Compares median of 3 samples before vs. after each point.
    threshold_P  : minimum |ΔP| in W to register as an event
    min_gap_s    : minimum seconds between consecutive events (debounce)
    """
    W = 3
    P = df["P_W"].values
    Q = df["Q_VAr"].values
    n = len(P)

    events      = []
    last_event  = -min_gap_s

    for i in range(W, n - W):
        if i - last_event < min_gap_s:
            continue
        dP = np.median(P[i:i + W]) - np.median(P[i - W:i])
        if abs(dP) >= threshold_P:
            dQ = np.median(Q[i:i + W]) - np.median(Q[i - W:i])
            events.append({
                "idx":       i,
                "timestamp": df["timestamp"].iloc[i],
                "dP":        float(dP),
                "dQ":        float(dQ),
            })
            last_event = i

    return events


def classify_events(events: list) -> tuple:
    """
    Match each detected event to an appliance and track on/off state.

    ON events  → nearest neighbour against signature database
    OFF events → nearest neighbour against currently active devices

    Returns (classified_events, active_at_end).
    Each classified event gains 'device', 'state', 'match_dist' fields.
    """
    active     = {}   # device → {"P": ..., "Q": ...}
    classified = []

    for ev in events:
        dP, dQ = ev["dP"], ev["dQ"]

        if dP > 0:
            device, dist = _match_on(dP, dQ, active)
            if device:
                active[device] = {"P": abs(dP), "Q": abs(dQ)}
            classified.append({**ev,
                                "device":     device or "Unbekannt",
                                "state":      "ON",
                                "match_dist": dist})
        else:
            device, dist = _match_off(dP, dQ, active)
            if device:
                active.pop(device, None)
            classified.append({**ev,
                                "device":     device or "Unbekannt",
                                "state":      "OFF",
                                "match_dist": dist})

    return classified, dict(active)


def build_timeline(events: list, n_samples: int) -> dict:
    """
    Convert a list of {idx, device, state} events into per-device boolean arrays.
    Works with both classified and ground-truth event lists.
    """
    timeline = {d: np.zeros(n_samples, dtype=bool) for d in APPLIANCES}
    on_since = {}   # device → turn-on sample index

    for ev in events:
        device, state, idx = ev["device"], ev["state"], ev["idx"]
        if device not in timeline:
            continue
        if state == "ON":
            on_since[device] = idx
        elif state == "OFF" and device in on_since:
            timeline[device][on_since.pop(device):idx] = True

    # Devices still active at end of recording
    for device, start in on_since.items():
        if device in timeline:
            timeline[device][start:] = True

    return timeline


# ---------------------------------------------------------------------------

def _match_on(dP: float, dQ: float, active: dict) -> tuple:
    best, best_d = None, float("inf")
    for name, sig in APPLIANCES.items():
        if name in active:
            continue   # already on — skip
        d = np.hypot(dP - sig["P"], dQ - sig["Q"])
        if d < best_d:
            best_d, best = d, name
    return best, best_d


def _match_off(dP: float, dQ: float, active: dict) -> tuple:
    if not active:
        return None, float("inf")
    best, best_d = None, float("inf")
    for name, vals in active.items():
        d = np.hypot(abs(dP) - vals["P"], abs(dQ) - vals["Q"])
        if d < best_d:
            best_d, best = d, name
    return best, best_d
