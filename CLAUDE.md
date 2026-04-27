# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Running Scripts

```bash
# Standalone demo
python sundayevening.py

# NILM batch pipeline (simulated data, saves PNG plots)
python -m nilm.main

# NILM live monitor (scrolling real-time graph, live detection)
python -m nilm.live
python -m nilm.live --speedup 60 --window 90 --seed 7

# Custom batch simulation
python -m nilm.main --duration 1800 --seed 7 --threshold 40

# Real meter data (CSV with columns: timestamp, P_W, Q_VAr)
python -m nilm.main --csv path/to/data.csv
```

## Dependencies

`sundayevening.py` uses only the Python standard library.

The NILM project (`nilm/`) requires:
```
pip install numpy pandas matplotlib
```

## Project Context

This is a coursework directory for the MSTS course (Simulation of Energy Systems), Semester 2 of the MAIT programme.

The main project is a **NILM (Non-Intrusive Load Monitoring)** system targeting the **Siemens 7KM2112-0BA00-2AA0** (SENTRON PAC2200) energy meter at 1 Hz Modbus sampling.

## NILM Architecture (`nilm/`)

```
nilm/
├── signatures.py   — Appliance signature database: (P, Q) per device at steady state
├── simulator.py    — Synthetic test data generator + ground truth (mirrors PAC2200 output)
├── detector.py     — Event detection (pre/post window median) + nearest-neighbour classifier
├── live.py         — Live monitor: StreamDetector + FuncAnimation scrolling graph
└── main.py         — Batch entry point: runs full pipeline, prints metrics, saves PNG plots
```

**Pipeline:** aggregate signal → edge detection on ΔP → (ΔP, ΔQ) matched to signature DB → device state timeline → sample-wise F1 evaluation.

**Signature calibration:** Before the real test, measure each device individually and update `APPLIANCES` in `signatures.py` with the actual (P, Q) values — this is the single most impactful improvement over the defaults.

**Real data format** (CSV from PAC2200 Modbus export): `timestamp, P_W, Q_VAr` minimum; `S_VA`, `PF` are computed if absent.
