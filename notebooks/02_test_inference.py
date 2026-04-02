"""
02_test_inference.py — Full sliding-window trajectory inference on test_FD001.

Sends every 30-cycle window of every test engine to the running API and
prints the anomaly score trajectory from healthy → warning → critical.

This is the real production scenario: every time 30 new cycles of sensor
data arrive for an engine, the system scores it and raises an alert if the
score crosses a threshold. We watch the score rise as the engine degrades.

Run from the project root (API must be running on localhost:8000):
    python notebooks/02_test_inference.py
"""

import sys
import time
import json
import yaml
import requests
import numpy as np
import pandas as pd
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent))


# ─────────────────────────────────────────────────────────────────────────────
# Load config — all column names, sensor lists, and thresholds come from here
# ─────────────────────────────────────────────────────────────────────────────

cfg           = yaml.safe_load(open("configs/config.yaml"))
DATA_CFG      = cfg["data"]
INF_CFG       = cfg["inference"]

RAW_PATH      = Path(DATA_CFG["raw_path"])
DROP_SENSORS  = DATA_CFG["drop_sensors"]
KEEP_SENSORS  = DATA_CFG["keep_sensors"]
SEQ_LEN       = DATA_CFG["sequence_length"]   # 30

COLS = (["engine_id", "cycle", "op1", "op2", "op3"]
        + [f"s{i}" for i in range(1, 22)])

# Health level boundaries from config (not hardcoded)
WARNING_LO  = INF_CFG["health_levels"]["warning"][0]    # 0.3
CRITICAL_LO = INF_CFG["health_levels"]["critical"][0]   # 0.7

API_URL = "http://localhost:8000"


# ─────────────────────────────────────────────────────────────────────────────
# Step 1 — Load raw test data and drop constant sensors
#
# Same load logic as preprocessing: whitespace-separated, no header,
# 7 constant sensors dropped. We work from raw data here because we want the
# full cycle-by-cycle history — the processed test_sequences.npy only keeps
# the last 30 cycles per engine, which is enough for prediction but not enough
# to plot a full trajectory.
# ─────────────────────────────────────────────────────────────────────────────

print("=" * 62)
print("  Full Trajectory Inference — test_FD001")
print("=" * 62)

test_df = pd.read_csv(
    RAW_PATH / "test_FD001.txt",
    sep=r"\s+", header=None, names=COLS,
)
test_df.drop(columns=DROP_SENSORS, inplace=True)
test_df.sort_values(["engine_id", "cycle"], inplace=True)

engine_ids = sorted(test_df["engine_id"].unique())
print(f"\n[Step 1] Loaded test_FD001.txt — "
      f"{len(engine_ids)} engines, {len(test_df):,} rows, "
      f"{len(KEEP_SENSORS)} sensor columns")


# ─────────────────────────────────────────────────────────────────────────────
# Step 2 — Build ALL sliding windows for ALL engines
#
# This is the real production scenario — every 30 cycles of new sensor data
# gets scored. We watch the score rise as the engine approaches failure.
#
# For an engine with T total cycles we produce (T - SEQ_LEN + 1) windows.
# The "label" of each window is the last cycle number it contains — that is
# the cycle at which the prediction would be made in production.
# ─────────────────────────────────────────────────────────────────────────────

all_windows   = []   # list of dicts: engine_id, end_cycle, sequence (30×14)
engine_meta   = {}   # engine_id → {total_cycles, window_indices: [start_idx, ...]}

for eid in engine_ids:
    eng      = test_df[test_df["engine_id"] == eid].reset_index(drop=True)
    sensors  = eng[KEEP_SENSORS].values     # (T, 14)
    T        = len(sensors)

    engine_meta[eid] = {
        "total_cycles":   T,
        "window_start":   len(all_windows),
        "n_windows":      max(0, T - SEQ_LEN + 1),
    }

    for start in range(T - SEQ_LEN + 1):
        end = start + SEQ_LEN
        all_windows.append({
            "engine_id": str(eid),
            "end_cycle": int(eng["cycle"].iloc[end - 1]),
            "sequence":  sensors[start:end].tolist(),
        })

total_windows = len(all_windows)
print(f"[Step 2] Created {total_windows:,} sliding windows across all engines")
print(f"         Window range per engine: "
      f"{min(m['n_windows'] for m in engine_meta.values())} – "
      f"{max(m['n_windows'] for m in engine_meta.values())} windows")


# ─────────────────────────────────────────────────────────────────────────────
# Step 3 — Send all windows to POST /predict/batch in a single API call
#
# We send the entire fleet at once to maximise GPU utilisation. The batch
# endpoint stacks all sequences into one tensor internally — far more efficient
# than looping over /predict for each window individually.
# ─────────────────────────────────────────────────────────────────────────────

batch_payload = [
    {"engine_id": w["engine_id"], "sequence": w["sequence"]}
    for w in all_windows
]

print(f"\n[Step 3] Sending {total_windows:,} windows to {API_URL}/predict/batch ...")

try:
    t0       = time.perf_counter()
    response = requests.post(
        f"{API_URL}/predict/batch",
        json=batch_payload,
        timeout=120,
    )
    api_ms   = (time.perf_counter() - t0) * 1000

    if response.status_code != 200:
        print(f"  API returned HTTP {response.status_code}: {response.text[:300]}")
        sys.exit(1)

    preds = response.json()["predictions"]

except requests.exceptions.ConnectionError:
    print("\n  ERROR: Cannot reach the API at http://localhost:8000")
    print("  Make sure the server is running:  python src/api/main.py")
    sys.exit(1)
except requests.exceptions.Timeout:
    print("\n  ERROR: API request timed out after 120 seconds")
    sys.exit(1)

print(f"         API responded in {api_ms:.0f}ms  "
      f"({api_ms / total_windows:.2f}ms per window)")

# Attach scores back to window metadata
for window, pred in zip(all_windows, preds):
    window["anomaly_score"] = pred["anomaly_score"]
    window["health_status"] = pred["health_status"]


# ─────────────────────────────────────────────────────────────────────────────
# Step 4 — Per-engine trajectory: print last 10 windows
#
# Showing every window for 100 engines would be ~10,000 lines. Instead we
# print the last 10 windows of each engine — these are the most important
# because they show the final degradation trend as the engine approached the
# test cutoff point. The full trajectory is used internally for step 5 metrics.
# ─────────────────────────────────────────────────────────────────────────────

print(f"\n[Step 4] Per-engine trajectory (last 10 windows per engine)")
print("-" * 62)

TAIL = 10   # how many terminal windows to print

for eid in engine_ids:
    meta   = engine_meta[eid]
    start  = meta["window_start"]
    n      = meta["n_windows"]
    wins   = all_windows[start: start + n]

    if not wins:
        continue

    # Print last TAIL windows
    for w in wins[-TAIL:]:
        alert_tag = "  ← ALERT" if w["health_status"] == "critical" else ""
        print(
            f"  Engine {eid:>3} | Cycle {w['end_cycle']:>4} | "
            f"Score: {w['anomaly_score']:.4f} | {w['health_status']}{alert_tag}"
        )
    print()   # blank line between engines


# ─────────────────────────────────────────────────────────────────────────────
# Step 5 — Find first warning cycle per engine
#
# The "early warning point" is the first window (lowest cycle number) where
# the anomaly score crossed the warning threshold (0.3).
# Cycles of warning = total_cycles − first_warning_cycle.
# Higher = better: more lead time for the maintenance team.
# ─────────────────────────────────────────────────────────────────────────────

print("[Step 5] First warning cycle per engine")
print("-" * 62)

warning_leads = []

for eid in engine_ids:
    meta   = engine_meta[eid]
    start  = meta["window_start"]
    n      = meta["n_windows"]
    total  = meta["total_cycles"]
    wins   = all_windows[start: start + n]

    first_warning = None
    for w in wins:
        if w["anomaly_score"] >= WARNING_LO:
            first_warning = w["end_cycle"]
            break

    if first_warning is not None:
        lead = total - first_warning
        warning_leads.append(lead)
        lead_str = f"Cycles of warning: {lead:>4}"
    else:
        lead_str = "Never reached warning"

    first_str = f"cycle {first_warning:>4}" if first_warning else "  never   "
    print(
        f"  Engine {eid:>3} | Total cycles: {total:>4} | "
        f"First warning at {first_str} | {lead_str}"
    )


# ─────────────────────────────────────────────────────────────────────────────
# Step 6 — Fleet-wide summary
# ─────────────────────────────────────────────────────────────────────────────

# Count how many engines reached each health level at any point
reached_warning  = 0
reached_critical = 0
stayed_healthy   = 0

last_status_counts = {"healthy": 0, "warning": 0, "critical": 0}

for eid in engine_ids:
    meta  = engine_meta[eid]
    start = meta["window_start"]
    n     = meta["n_windows"]
    wins  = all_windows[start: start + n]

    if not wins:
        continue

    scores   = [w["anomaly_score"] for w in wins]
    max_score = max(scores)

    if max_score >= CRITICAL_LO:
        reached_critical += 1
    elif max_score >= WARNING_LO:
        reached_warning += 1
    else:
        stayed_healthy += 1

    # Last window status — what state was each engine in at test cutoff?
    last_status_counts[wins[-1]["health_status"]] += 1

avg_lead = float(np.mean(warning_leads)) if warning_leads else 0.0
min_lead = int(np.min(warning_leads))    if warning_leads else 0
max_lead = int(np.max(warning_leads))    if warning_leads else 0

print()
print("=" * 62)
print("  Full Trajectory Inference — test_FD001")
print("=" * 62)
print(f"  Total engines scored     : {len(engine_ids)}")
print(f"  Total windows sent       : {total_windows:,}")
print(f"  API total time           : {api_ms:.0f}ms")
print()
print(f"  Engines that reached WARNING   : {reached_warning + reached_critical:>3} / {len(engine_ids)}")
print(f"  Engines that reached CRITICAL  : {reached_critical:>3} / {len(engine_ids)}")
print(f"  Engines always stayed HEALTHY  : {stayed_healthy:>3} / {len(engine_ids)}")
print()
if warning_leads:
    print(f"  Avg cycles of warning before end : {avg_lead:.1f} cycles")
    print(f"  Min warning lead time            : {min_lead} cycles")
    print(f"  Max warning lead time            : {max_lead} cycles")
else:
    print(f"  No engines reached the warning threshold")
print()
print(f"  Sanity check — last window health status:")
print(f"  Healthy  : {last_status_counts['healthy']:>3} engines")
print(f"  Warning  : {last_status_counts['warning']:>3} engines")
print(f"  Critical : {last_status_counts['critical']:>3} engines")
print("=" * 62)
