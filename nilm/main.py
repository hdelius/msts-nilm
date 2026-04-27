"""
NILM pipeline entry point.

Usage (from the MSTS/ project root):
    python -m nilm.main                     # default: 3600 s, seed 42
    python -m nilm.main --duration 1800 --seed 7
    python -m nilm.main --csv my_data.csv   # run on real meter export

CSV format expected from the Siemens 7KM2112 Modbus export:
    timestamp, P_W, Q_VAr   (minimum required columns)
    S_VA and PF are optional — computed if absent.
"""

import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

import argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

from nilm.signatures  import APPLIANCES
from nilm.simulator   import simulate_household
from nilm.detector    import detect_events, classify_events, build_timeline


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def evaluate(pred: dict, gt: dict, n: int) -> dict:
    """Sample-wise precision / recall / F1 per device (only active devices)."""
    results = {}
    for device in APPLIANCES:
        p = pred.get(device, np.zeros(n, dtype=bool))
        g = gt.get(device,   np.zeros(n, dtype=bool))
        if not np.any(g) and not np.any(p):
            continue
        tp = np.sum(p & g)
        fp = np.sum(p & ~g)
        fn = np.sum(~p & g)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec  = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1   = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        results[device] = {"precision": prec, "recall": rec, "f1": f1}
    return results


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_results(df, detected, pred_tl, gt_tl, metrics, out_path="nilm_result.png"):
    active = [d for d in APPLIANCES
              if np.any(gt_tl.get(d, [])) or np.any(pred_tl.get(d, []))]
    n_dev  = max(len(active), 1)
    t      = np.arange(len(df)) / 60   # minutes

    fig, axes = plt.subplots(
        3, 1, figsize=(14, 3 + n_dev * 0.7),
        gridspec_kw={"height_ratios": [2, n_dev, n_dev]},
    )

    # — Panel 1: aggregate signal + event markers —
    ax = axes[0]
    ax.plot(t, df["P_W"],   color="steelblue", lw=0.8, label="P (W)")
    ax.plot(t, df["Q_VAr"], color="coral",     lw=0.8, alpha=0.7, label="Q (VAr)")
    for ev in detected:
        color = "#2ca02c" if ev["dP"] > 0 else "#d62728"
        ax.axvline(ev["idx"] / 60, color=color, lw=0.7, alpha=0.5)
    ax.set_ylabel("Leistung")
    ax.set_title("Aggregiertes Signal — Siemens 7KM2112 (simuliert, 1 Hz)")
    ax.legend(loc="upper right", fontsize=8)
    ax.grid(True, alpha=0.3)

    # — Panel 2 & 3: Gantt charts —
    _gantt(axes[1], gt_tl,   active, t, "#1f77b4", "Ground Truth")
    _gantt(axes[2], pred_tl, active, t, "#2ca02c", "NILM Vorhersage")
    axes[2].set_xlabel("Zeit (min)")

    plt.tight_layout()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    print(f"\nPlot gespeichert: {out_path}")
    plt.show()

    # — P-Q scatter: signatures vs. detected events —
    fig2, ax2 = plt.subplots(figsize=(8, 6))
    for name, sig in APPLIANCES.items():
        ax2.scatter(sig["P"], sig["Q"], s=120, zorder=3)
        ax2.annotate(name, (sig["P"], sig["Q"]),
                     textcoords="offset points", xytext=(6, 3), fontsize=7)
    for ev in detected:
        color = "#2ca02c" if ev["dP"] > 0 else "#d62728"
        ax2.scatter(abs(ev["dP"]), abs(ev["dQ"]),
                    marker="x", s=60, color=color, lw=1.5, zorder=4)
    on_patch  = mpatches.Patch(color="#2ca02c", label="Event ON")
    off_patch = mpatches.Patch(color="#d62728", label="Event OFF")
    ax2.legend(handles=[on_patch, off_patch], fontsize=8)
    ax2.set_xlabel("ΔP (W)")
    ax2.set_ylabel("ΔQ (VAr)")
    ax2.set_title("P-Q Signaturraum: Datenbank (o) vs. erkannte Events (x)")
    ax2.grid(True, alpha=0.3)
    scatter_path = out_path.replace(".png", "_pq.png")
    plt.savefig(scatter_path, dpi=150, bbox_inches="tight")
    print(f"P-Q-Plot gespeichert: {scatter_path}")
    plt.show()


def _gantt(ax, timeline, devices, t, color, title):
    ax.set_title(title)
    ax.set_yticks(range(len(devices)))
    ax.set_yticklabels(devices, fontsize=8)
    ax.set_xlim(t[0], t[-1])
    ax.set_ylim(-0.5, len(devices) - 0.5)
    ax.grid(True, axis="x", alpha=0.3)
    for i, device in enumerate(devices):
        state   = timeline.get(device, np.zeros(len(t), dtype=bool))
        changes = np.diff(state.astype(int), prepend=0, append=0)
        for s, e in zip(np.where(changes == 1)[0], np.where(changes == -1)[0]):
            ax.barh(i, (e - s) / 60, left=s / 60, height=0.6,
                    color=color, alpha=0.75)


# ---------------------------------------------------------------------------
# Console report
# ---------------------------------------------------------------------------

def print_report(classified, metrics):
    print("\n=== Erkannte Events ===")
    print(f"{'t(s)':>6}  {'Typ':3}  {'Gerät':<20}  {'dP(W)':>8}  {'dQ(VAr)':>8}  {'Dist':>6}")
    print("-" * 64)
    for ev in classified:
        print(f"{ev['idx']:6d}  {ev['state']:3s}  {ev['device']:<20}  "
              f"{ev['dP']:>+8.1f}  {ev['dQ']:>+8.1f}  {ev['match_dist']:>6.1f}")

    if not metrics:
        return
    print("\n=== Evaluation (sample-weise) ===")
    print(f"{'Gerät':<20}  {'Precision':>10}  {'Recall':>8}  {'F1':>6}")
    print("-" * 50)
    for device, m in sorted(metrics.items(), key=lambda x: -x[1]["f1"]):
        print(f"{device:<20}  {m['precision']:>10.2f}  {m['recall']:>8.2f}  {m['f1']:>6.2f}")
    macro_f1 = np.mean([m["f1"] for m in metrics.values()])
    print(f"\nMakro-F1: {macro_f1:.3f}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def run(duration_s=3600, seed=42, csv_path=None, threshold=40.0):
    if csv_path:
        print(f"Lade Messdaten: {csv_path}")
        df = pd.read_csv(csv_path, parse_dates=["timestamp"])
        if "S_VA" not in df:
            df["S_VA"] = np.sqrt(df["P_W"]**2 + df["Q_VAr"]**2)
        if "PF" not in df:
            df["PF"] = np.where(df["S_VA"] > 1, df["P_W"] / df["S_VA"], 1.0)
        ground_truth = None
    else:
        print(f"Simuliere Haushalt ({duration_s} s, seed={seed}) ...")
        df, ground_truth = simulate_household(duration_s=duration_s, fs=1, seed=seed)
        print(f"  -> {len(ground_truth)} Ground-Truth-Events generiert")

    n = len(df)
    print(f"  -> {n} Messpunkte ({n / 60:.1f} min)\n")

    print(f"Event-Detektion (Schwelle {threshold} W) ...")
    detected = detect_events(df, threshold_P=threshold, min_gap_s=5)
    print(f"  -> {len(detected)} Events erkannt")

    classified, active_at_end = classify_events(detected)

    pred_tl = build_timeline(classified,   n)
    gt_tl   = build_timeline(ground_truth, n) if ground_truth else {}

    metrics = evaluate(pred_tl, gt_tl, n) if ground_truth else {}

    print_report(classified, metrics)

    if active_at_end:
        print(f"\nNoch aktiv am Ende: {', '.join(active_at_end.keys())}")

    plot_results(df, detected, pred_tl, gt_tl, metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NILM — Siemens 7KM2112")
    parser.add_argument("--duration", type=int,   default=3600, help="Simulationsdauer in Sekunden")
    parser.add_argument("--seed",     type=int,   default=42,   help="Zufalls-Seed")
    parser.add_argument("--csv",      type=str,   default=None, help="Pfad zu realen Messdaten (CSV)")
    parser.add_argument("--threshold",type=float, default=40.0, help="Erkennungsschwelle in W")
    args = parser.parse_args()
    run(duration_s=args.duration, seed=args.seed,
        csv_path=args.csv, threshold=args.threshold)
