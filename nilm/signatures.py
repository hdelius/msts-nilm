"""
Steady-state power signatures for common household appliances (230 V / 50 Hz).
P: active power (W), Q: reactive power (VAr).
min/max_on_s: typical run-time range in seconds — used only by the simulator.

Real-world use: measure each device individually and update these values.
"""

APPLIANCES = {
    "Kühlschrank":    {"P": 150,  "Q": 35,  "min_on_s": 300,  "max_on_s": 600},
    "Wasserkocher":   {"P": 2200, "Q": 10,  "min_on_s": 90,   "max_on_s": 180},
    "Waschmaschine":  {"P": 2050, "Q": 400, "min_on_s": 1800, "max_on_s": 3600},
    "Mikrowelle":     {"P": 950,  "Q": 180, "min_on_s": 60,   "max_on_s": 300},
    "Geschirrspüler": {"P": 1800, "Q": 300, "min_on_s": 3600, "max_on_s": 5400},
    "Fernseher":      {"P": 95,   "Q": 30,  "min_on_s": 600,  "max_on_s": 7200},
    "Laptop":         {"P": 65,   "Q": 12,  "min_on_s": 1800, "max_on_s": 14400},
    "Haartrockner":   {"P": 1500, "Q": 15,  "min_on_s": 120,  "max_on_s": 600},
    "Kaffeemaschine": {"P": 1200, "Q": 85,  "min_on_s": 180,  "max_on_s": 600},
    "Toaster":        {"P": 850,  "Q": 8,   "min_on_s": 120,  "max_on_s": 300},
}

STANDBY_P = 80   # W   — always-on base load (router, clocks, etc.)
STANDBY_Q = 20   # VAr
