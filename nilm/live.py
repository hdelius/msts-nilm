"""
NILM Live Monitor — scrollender Echtzeit-Graph mit Live-Geräteerkennung.

Simuliert den Siemens 7KM2112 und wertet das Signal sofort aus,
während die Daten "eintreffen". Erkannte Events werden direkt im
Diagramm eingezeichnet.

Usage (from project root):
    python -m nilm.live                          # 3600 s, 30x Echtzeit
    python -m nilm.live --speedup 60 --seed 7
    python -m nilm.live --duration 1800 --window 90
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import argparse
from collections import deque
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import matplotlib.patches as mpatches

from nilm.simulator  import simulate_household
from nilm.signatures import APPLIANCES


# ---------------------------------------------------------------------------
# Incremental (streaming) event detector
# ---------------------------------------------------------------------------

class StreamDetector:
    """
    Detects power step-changes one sample at a time.
    Uses a pre/post median window — identical logic to batch detect_events(),
    but operates on a rolling deque instead of the full array.
    Reports events with a W-sample lag (3 s at 1 Hz).
    """

    def __init__(self, threshold_P: float = 40.0, min_gap_s: int = 5, window: int = 3):
        self.threshold = threshold_P
        self.min_gap   = min_gap_s
        self.W         = window
        self.buf_P     = deque(maxlen=2 * window)
        self.buf_Q     = deque(maxlen=2 * window)
        self.n_seen    = 0
        self.last_ev   = -min_gap_s   # global sample index of last event

    def push(self, p: float, q: float):
        """
        Feed one new sample.
        Returns dict {idx, dP, dQ} if an event is detected, else None.
        idx is W samples behind the current time (look-ahead lag).
        """
        self.buf_P.append(p)
        self.buf_Q.append(q)
        self.n_seen += 1

        if len(self.buf_P) < 2 * self.W:
            return None

        eval_idx = self.n_seen - self.W
        if eval_idx - self.last_ev < self.min_gap:
            return None

        bp = list(self.buf_P)
        bq = list(self.buf_Q)
        dP = float(np.median(bp[self.W:]) - np.median(bp[:self.W]))

        if abs(dP) < self.threshold:
            return None

        dQ = float(np.median(bq[self.W:]) - np.median(bq[:self.W]))
        self.last_ev = eval_idx
        return {"idx": eval_idx, "dP": dP, "dQ": dQ}


# ---------------------------------------------------------------------------
# Inline classifier (avoids circular import; mirrors detector.py logic)
# ---------------------------------------------------------------------------

def _match_on(dP, dQ, active):
    best, bd = None, float("inf")
    for name, sig in APPLIANCES.items():
        if name in active:
            continue
        d = np.hypot(dP - sig["P"], dQ - sig["Q"])
        if d < bd:
            bd, best = d, name
    return best, bd


def _match_off(dP, dQ, active):
    if not active:
        return None, float("inf")
    best, bd = None, float("inf")
    for name, vals in active.items():
        d = np.hypot(abs(dP) - vals["P"], abs(dQ) - vals["Q"])
        if d < bd:
            bd, best = d, name
    return best, bd


def _classify(dP, dQ, active):
    if dP > 0:
        device, dist = _match_on(dP, dQ, active)
        state = "ON"
        if device:
            active[device] = {"P": abs(dP), "Q": abs(dQ)}
    else:
        device, dist = _match_off(dP, dQ, active)
        state = "OFF"
        if device:
            active.pop(device, None)
    return device or "Unbekannt", state, dist


# ---------------------------------------------------------------------------
# Live visualisation
# ---------------------------------------------------------------------------

# Colour theme
_BG     = "#0f0e17"
_PANEL  = "#1a1a2e"
_GRID   = "#252545"
_TXT    = "#fffffe"
_DIM    = "#888aaa"
_C_ON   = "#66bb6a"
_C_OFF  = "#ef5350"
_C_P    = "#4fc3f7"
_C_Q    = "#ffb74d"


def run_live(duration_s: int = 3600, fs: int = 1, seed: int = 42,
             speedup: int = 30, window_s: int = 120,
             threshold: float = 40.0):

    # --- pre-generate all simulated meter data ---
    print(f"Generiere Simulation ({duration_s} s, seed={seed}) ...")
    df, ground_truth = simulate_household(duration_s=duration_s, fs=fs, seed=seed)
    n     = len(df)
    P_all = df["P_W"].values
    Q_all = df["Q_VAr"].values
    print(f"  -> {n} Datenpunkte bereit  |  {len(ground_truth)} Ground-Truth-Events")
    print(f"  -> Visualisierung startet ({speedup}x Echtzeit, Fenster {window_s} s) ...\n")

    # --- state ---
    detector   = StreamDetector(threshold_P=threshold)
    active     = {}          # currently-on devices
    t_data     = []
    P_data     = []
    Q_data     = []
    ev_list    = []          # all classified events so far
    cur_idx    = [0]         # mutable int for closure

    # --- colour map (one colour per appliance, stable across frames) ---
    device_names  = list(APPLIANCES.keys())
    cmap          = plt.colormaps["tab10"].resampled(len(device_names))
    dev_color     = {name: cmap(i) for i, name in enumerate(device_names)}

    # ---- build figure ------------------------------------------------
    fig = plt.figure(figsize=(14, 7.5), facecolor=_BG)
    gs  = fig.add_gridspec(2, 1, height_ratios=[5, 1], hspace=0.06,
                           top=0.94, bottom=0.08, left=0.07, right=0.97)
    ax      = fig.add_subplot(gs[0])    # power signal
    ax_bar  = fig.add_subplot(gs[1])    # device status strip

    for a in (ax, ax_bar):
        a.set_facecolor(_PANEL)
        for sp in a.spines.values():
            sp.set_color(_GRID)
        a.tick_params(colors=_DIM, labelsize=8)

    fig.suptitle(
        "NILM Live Monitor  —  Siemens 7KM2112-0BA00-2AA0  (1 Hz Modbus)",
        color=_TXT, fontsize=11, fontweight="bold",
    )

    # power lines
    line_P, = ax.plot([], [], color=_C_P,  lw=1.3, label="P  Wirkleistung (W)",  zorder=2)
    line_Q, = ax.plot([], [], color=_C_Q, lw=1.0, alpha=0.55,
                      label="Q  Blindleistung (VAr)", zorder=2)
    ax.set_ylabel("Leistung", color=_DIM, fontsize=9)
    ax.set_ylim(-100, 3300)
    ax.grid(True, alpha=0.12, color=_GRID, zorder=0)
    ax.legend(loc="upper left", fontsize=8,
              facecolor=_PANEL, labelcolor=_TXT,
              framealpha=0.9, edgecolor=_GRID)

    # top-right info text
    info_text = ax.text(
        0.995, 0.975,
        "t = 0:00  |  Events: 0",
        transform=ax.transAxes, color=_DIM,
        fontsize=8, ha="right", va="top",
    )

    # ---- device status strip ----------------------------------------
    ax_bar.set_xlim(0, 1)
    ax_bar.set_ylim(0, 1)
    ax_bar.axis("off")

    ax_bar.text(0.003, 0.5, "Geräte:", color=_DIM,
                fontsize=8, va="center", transform=ax_bar.transAxes)

    n_dev      = len(device_names)
    x_step     = 0.84 / n_dev
    bar_patches = {}   # device -> Rectangle artist
    bar_labels  = {}   # device -> Text artist
    for i, name in enumerate(device_names):
        xc = 0.10 + i * x_step + x_step / 2
        rect = mpatches.FancyBboxPatch(
            (xc - x_step * 0.44, 0.12), x_step * 0.88, 0.76,
            boxstyle="round,pad=0.02",
            linewidth=0.8, edgecolor="#333355",
            facecolor="#1e1e3a",
            transform=ax_bar.transAxes, clip_on=False,
        )
        ax_bar.add_patch(rect)
        lbl = ax_bar.text(
            xc, 0.5, name,
            color="#444466", fontsize=6.8, va="center", ha="center",
            transform=ax_bar.transAxes, fontweight="normal",
        )
        bar_patches[name] = rect
        bar_labels[name]  = lbl

    # ---- animation update function ----------------------------------
    INTERVAL_MS = 150   # ms per frame

    def update(_frame):
        if cur_idx[0] >= n:
            return

        steps = max(1, int(speedup * INTERVAL_MS / 1000))
        end   = min(cur_idx[0] + steps, n)

        new_events = []
        for i in range(cur_idx[0], end):
            p, q = float(P_all[i]), float(Q_all[i])
            t_data.append(i / fs)
            P_data.append(p)
            Q_data.append(q)

            raw_ev = detector.push(p, q)
            if raw_ev:
                device, state, dist = _classify(raw_ev["dP"], raw_ev["dQ"], active)
                ev_full = {**raw_ev, "device": device,
                           "state": state, "dist": dist}
                ev_list.append(ev_full)
                new_events.append(ev_full)

        cur_idx[0] = end

        if not t_data:
            return

        t_arr = np.asarray(t_data)
        P_arr = np.asarray(P_data)
        Q_arr = np.asarray(Q_data)

        # update signal lines
        line_P.set_data(t_arr, P_arr)
        line_Q.set_data(t_arr, Q_arr)

        # scroll x-axis
        t_now = t_arr[-1]
        ax.set_xlim(max(0.0, t_now - window_s), t_now + window_s * 0.05)
        ax.set_xlabel(f"Simulationszeit (s)", color=_DIM, fontsize=9)

        # draw new event markers
        for ev in new_events:
            t_ev  = ev["idx"] / fs
            color = dev_color.get(ev["device"], (1, 1, 1, 1))
            lc    = _C_ON if ev["state"] == "ON" else _C_OFF
            tag   = "EIN" if ev["state"] == "ON" else "AUS"

            ax.axvline(t_ev, color=lc, lw=0.9, alpha=0.75, zorder=3)

            # alternate label height to prevent overlap
            y_label = 2850 if len(ev_list) % 2 == 0 else 2300
            ax.text(
                t_ev, y_label,
                f"[{tag}]  {ev['device']}",
                color=color, fontsize=6.5, rotation=90,
                va="bottom", ha="right", zorder=5,
            )

            print(f"  t={ev['idx']:5d}s  {ev['state']:3s}  {ev['device']:<20}"
                  f"  dP={ev['dP']:+7.1f} W  dist={ev['dist']:.0f}")

        # update status strip colours
        for name, rect in bar_patches.items():
            if name in active:
                c = dev_color[name]
                rect.set_facecolor((*c[:3], 0.35))
                rect.set_edgecolor(c)
                bar_labels[name].set_color(c)
                bar_labels[name].set_fontweight("bold")
            else:
                rect.set_facecolor("#1e1e3a")
                rect.set_edgecolor("#333355")
                bar_labels[name].set_color("#444466")
                bar_labels[name].set_fontweight("normal")

        mins, secs = divmod(int(t_now), 60)
        status = "FERTIG" if cur_idx[0] >= n else f"t = {mins}:{secs:02d}"
        info_text.set_text(f"{status}  |  Events erkannt: {len(ev_list)}")

    ani = animation.FuncAnimation(   # noqa: F841 (must stay referenced)
        fig, update,
        interval=INTERVAL_MS,
        cache_frame_data=False,
    )

    plt.show()

    # final console summary
    print(f"\n{'='*54}")
    print(f"Simulation beendet.  {len(ev_list)} Events erkannt.\n")
    if ev_list:
        print(f"{'t(s)':>6}  {'Typ':3}  {'Gerät':<20}  {'dP(W)':>8}  {'dist':>6}")
        print("-" * 48)
        for ev in ev_list:
            m, s = divmod(ev["idx"], 60)
            print(f"{ev['idx']:6d}  {ev['state']:3s}  {ev['device']:<20}"
                  f"  {ev['dP']:>+8.1f}  {ev['dist']:>6.0f}")


# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NILM Live Monitor")
    parser.add_argument("--duration",  type=int,   default=3600,
                        help="Simulationsdauer in Sekunden (default: 3600)")
    parser.add_argument("--seed",      type=int,   default=42,
                        help="Zufalls-Seed fuer die Simulation (default: 42)")
    parser.add_argument("--speedup",   type=int,   default=30,
                        help="Wiedergabegeschwindigkeit: 1=Echtzeit, 30=30x (default: 30)")
    parser.add_argument("--window",    type=int,   default=120,
                        help="Sichtbares Zeitfenster in Sekunden (default: 120)")
    parser.add_argument("--threshold", type=float, default=40.0,
                        help="Mindest-Sprung in W zum Ausloesen eines Events (default: 40)")
    args = parser.parse_args()

    run_live(
        duration_s=args.duration, fs=1,
        seed=args.seed,      speedup=args.speedup,
        window_s=args.window, threshold=args.threshold,
    )
