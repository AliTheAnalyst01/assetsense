"""
preprocess.py — Leakage-free preprocessing pipeline for NASA CMAPSS FD001.

Run from the project root:
    python src/data/preprocess.py

Design principle: information only flows forward.
    raw data → engine-ID split → scaler fit on train-healthy only
             → transform all splits → windows → saved arrays

Nothing from val or test ever touches the scaler fit or the window filter.
All settings come from configs/config.yaml. Nothing is hardcoded.
"""

import numpy as np
import pandas as pd
import joblib
import yaml
from pathlib import Path
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split


# ─────────────────────────────────────────────────────────────────────────────
# Utility — config loader
# ─────────────────────────────────────────────────────────────────────────────

def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def _col_names() -> list[str]:
    """26-column header: engine_id, cycle, op1-3, s1-s21."""
    return (
        ["engine_id", "cycle", "op1", "op2", "op3"]
        + [f"s{i}" for i in range(1, 22)]
    )


# ─────────────────────────────────────────────────────────────────────────────
# Step 1 — Load raw data
#
# The .txt files have no header and use whitespace as a delimiter.
# We assign column names so every downstream step can reference sensors by
# name (s4, s11, …) rather than fragile integer indices.
# RUL_FD001.txt holds one ground-truth RUL value per test engine — these are
# the labels we evaluate against at the end.
# ─────────────────────────────────────────────────────────────────────────────

def step1_load_raw(
    raw_path: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:

    cols = _col_names()
    raw  = Path(raw_path)

    train = pd.read_csv(
        raw / "train_FD001.txt",
        sep=r"\s+", header=None, names=cols,
    )
    test = pd.read_csv(
        raw / "test_FD001.txt",
        sep=r"\s+", header=None, names=cols,
    )
    rul_labels = pd.read_csv(
        raw / "RUL_FD001.txt",
        sep=r"\s+", header=None, names=["rul_at_cutoff"],
    )

    print(f"[Step 1] train {train.shape} | test {test.shape} "
          f"| RUL labels {rul_labels.shape}")
    return train, test, rul_labels


# ─────────────────────────────────────────────────────────────────────────────
# Step 2 — Add RUL column to train, cap it, drop constant sensors
#
# RUL = (max cycle the engine ever reached) − (current cycle).
# At failure the last row of every engine has RUL = 0.
#
# Why cap at 125?
# Engines at RUL = 300 and RUL = 200 produce nearly identical sensor readings
# — both are perfectly healthy. Treating them differently wastes model capacity
# on a distinction that does not exist in the data. The cap tells the model:
# "anything above 125 is 'healthy enough', focus on the degradation zone."
#
# Why drop sensors here (before the split)?
# The 7 dropped sensors have zero variance across ALL engines — they are
# constants baked into the simulation, not real measurements. Dropping them
# once here keeps every downstream step consistent.
# ─────────────────────────────────────────────────────────────────────────────

def step2_add_rul_and_drop(
    train:       pd.DataFrame,
    test:        pd.DataFrame,
    rul_cap:     int,
    drop_cols:   list[str],
) -> tuple[pd.DataFrame, pd.DataFrame]:

    # Compute RUL for every training row
    max_cycle = (
        train.groupby("engine_id")["cycle"]
        .max()
        .rename("max_cycle")
    )
    train = train.join(max_cycle, on="engine_id")
    train["RUL"] = (train["max_cycle"] - train["cycle"]).clip(upper=rul_cap)
    train.drop(columns=["max_cycle"], inplace=True)

    # Drop constant sensors from both sets
    train = train.drop(columns=drop_cols, errors="ignore")
    test  = test.drop(columns=drop_cols, errors="ignore")

    remaining = [c for c in train.columns if c.startswith("s")]
    print(f"[Step 2] RUL capped at {rul_cap}. Range: "
          f"{int(train['RUL'].min())} → {int(train['RUL'].max())}. "
          f"Dropped {len(drop_cols)} sensors. Kept {len(remaining)}: {remaining}")
    return train, test


# ─────────────────────────────────────────────────────────────────────────────
# Step 3 — Split by engine ID (leakage prevention)
#
# WHY split by engine ID and NOT by row?
#
# If we split by row (e.g., first 80% of rows → train, last 20% → val),
# a sliding window from the "val" portion of an engine will overlap with
# windows from the "train" portion of the SAME engine. The model would see
# nearly identical 30-cycle windows in both splits — it would memorise the
# specific engine's trajectory rather than learning general health patterns.
# This is called window overlap leakage: val performance looks great but the
# model fails on truly unseen engines.
#
# Splitting by engine ID guarantees zero overlap: every cycle of a given
# engine belongs to exactly one split. The model is evaluated on engines it
# has never seen a single cycle from during training.
# ─────────────────────────────────────────────────────────────────────────────

def step3_engine_split(
    train:     pd.DataFrame,
    test_size: float = 0.2,
    seed:      int   = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, list, list]:

    all_engine_ids = sorted(train["engine_id"].unique())

    train_ids, val_ids = train_test_split(
        all_engine_ids,
        test_size=test_size,
        random_state=seed,
    )

    train_df = train[train["engine_id"].isin(train_ids)].copy()
    val_df   = train[train["engine_id"].isin(val_ids)].copy()

    print(f"[Step 3] Engine split — train engines: {len(train_ids)} "
          f"({len(train_df):,} rows) | val engines: {len(val_ids)} "
          f"({len(val_df):,} rows)")
    return train_df, val_df, train_ids, val_ids


# ─────────────────────────────────────────────────────────────────────────────
# Step 4 — Fit scaler on train-engine healthy rows only; transform all splits
#
# WHY fit on healthy rows only?
# Healthy rows (RUL > 100) represent the engine in its normal operating state.
# If we fit the scaler on all rows — including degraded ones — the degraded
# sensor extremes stretch the scale, compressing the healthy readings into a
# narrower band. The VAE would then see healthy data as non-zero-centered and
# learn a biased "normal", making it harder to detect drift.
#
# WHY never refit on val or test?
# Refitting on val/test would let information about those splits leak into the
# scale factors, artificially inflating held-out performance. The scaler must
# be fit once on training data and applied identically everywhere — just as it
# would be at production inference time when no ground truth is available.
#
# The saved scaler.pkl is the same object that inference will load; there is
# exactly one source of truth for the feature scale.
# ─────────────────────────────────────────────────────────────────────────────

def step4_scale(
    train_df:             pd.DataFrame,
    val_df:               pd.DataFrame,
    test_df:              pd.DataFrame,
    keep_sensors:         list[str],
    healthy_rul_threshold: int,
    processed_path:       str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, int]:

    # Fit only on the healthy portion of training engines
    healthy_mask = train_df["RUL"] > healthy_rul_threshold
    healthy_rows = train_df.loc[healthy_mask, keep_sensors]
    n_healthy    = len(healthy_rows)

    scaler = MinMaxScaler()
    scaler.fit(healthy_rows)

    # Transform every split with the same fitted scaler — never refit
    train_df = train_df.copy()
    val_df   = val_df.copy()
    test_df  = test_df.copy()

    train_df[keep_sensors] = scaler.transform(train_df[keep_sensors])
    val_df[keep_sensors]   = scaler.transform(val_df[keep_sensors])
    test_df[keep_sensors]  = scaler.transform(test_df[keep_sensors])

    # Save scaler for inference
    out = Path(processed_path)
    out.mkdir(parents=True, exist_ok=True)
    scaler_path = out / "scaler.pkl"
    joblib.dump(scaler, scaler_path)

    print(f"[Step 4] Scaler fitted on {n_healthy:,} healthy train rows "
          f"(RUL > {healthy_rul_threshold}). Saved → {scaler_path}")
    return train_df, val_df, test_df, n_healthy


# ─────────────────────────────────────────────────────────────────────────────
# Step 5 — Sliding windows from TRAIN engines (healthy windows only)
#
# We slide a window of `sequence_length` (30) cycles across each training
# engine's full history. A window is kept only if the LAST row of that window
# has RUL > healthy_rul_threshold. This means every window fed to the VAE
# during training ends while the engine is still in its normal health state.
#
# Why filter by the LAST row?
# The last row is the "current moment" from the model's perspective. If the
# last row is already degraded, we are teaching the VAE that degradation is
# normal — which destroys its ability to raise an anomaly alarm later.
# The first 29 rows of the window can include slightly degraded data; the
# model will learn to reconstruct gradual decline only up to the healthy
# boundary. Anything beyond that will cause high reconstruction error at test
# time — exactly the signal we want.
#
# Output: (N, 30, 14)  — N healthy windows across all training engines.
# ─────────────────────────────────────────────────────────────────────────────

def step5_train_windows(
    train_df:             pd.DataFrame,
    train_ids:            list,
    keep_sensors:         list[str],
    sequence_length:      int,
    healthy_rul_threshold: int,
) -> np.ndarray:

    windows = []

    for eid in train_ids:
        grp = (train_df[train_df["engine_id"] == eid]
               .sort_values("cycle")
               .reset_index(drop=True))

        sensors = grp[keep_sensors].values   # (T, 14)
        ruls    = grp["RUL"].values           # (T,)

        for start in range(len(grp) - sequence_length + 1):
            end = start + sequence_length
            # Keep only if the window endpoint is still in the healthy zone
            if ruls[end - 1] > healthy_rul_threshold:
                windows.append(sensors[start:end])

    arr = np.array(windows, dtype=np.float32)
    print(f"[Step 5] Train sequences: {arr.shape}  "
          f"(windows × timesteps × sensors)")
    return arr


# ─────────────────────────────────────────────────────────────────────────────
# Step 6 — Sliding windows from VAL engines (ALL windows, with RUL labels)
#
# Validation is fundamentally different from training: we need to see ALL
# windows — both healthy and degraded — so we can check whether the model's
# anomaly score correctly rises as engines approach failure.
#
# If we filtered val to healthy-only (like train), we would never evaluate
# the model on the degraded signal it is supposed to detect. Validation would
# tell us nothing about whether the VAE actually works as an anomaly detector.
#
# We also save the RUL of the LAST row of each window (val_ruls.npy).
# This becomes the x-axis when we plot "anomaly score vs RUL" at evaluation
# time — we expect a clear negative trend (score rises as RUL falls).
#
# Output: (M, 30, 14) and (M,)  — all windows and their endpoint RUL values.
# ─────────────────────────────────────────────────────────────────────────────

def step6_val_windows(
    val_df:          pd.DataFrame,
    val_ids:         list,
    keep_sensors:    list[str],
    sequence_length: int,
) -> tuple[np.ndarray, np.ndarray]:

    windows  = []
    rul_ends = []

    for eid in val_ids:
        grp = (val_df[val_df["engine_id"] == eid]
               .sort_values("cycle")
               .reset_index(drop=True))

        sensors = grp[keep_sensors].values
        ruls    = grp["RUL"].values

        for start in range(len(grp) - sequence_length + 1):
            end = start + sequence_length
            windows.append(sensors[start:end])
            rul_ends.append(ruls[end - 1])   # RUL at the last timestep

    arr      = np.array(windows,  dtype=np.float32)
    arr_ruls = np.array(rul_ends, dtype=np.float32)

    print(f"[Step 6] Val sequences: {arr.shape} | "
          f"Val RUL labels: {arr_ruls.shape}  "
          f"(RUL range {int(arr_ruls.min())} → {int(arr_ruls.max())})")
    return arr, arr_ruls


# ─────────────────────────────────────────────────────────────────────────────
# Step 7 — Test sequences (last window per engine) + ground-truth RUL
#
# The test set is already truncated at an unknown point before failure.
# We take the LAST `sequence_length` cycles of each test engine as one window
# — this is the most recent sensor snapshot available, which is exactly what
# a deployed system would have at the moment of inference.
#
# If an engine has fewer than `sequence_length` recorded cycles we left-pad
# with zeros (the scaler outputs values in [0,1], so zero-padding is neutral
# and does not introduce fake signal near the edges).
#
# The true RUL at the cutoff point comes from RUL_FD001.txt (one value per
# engine, in engine-ID order). These are our final evaluation labels.
#
# Output: (100, 30, 14) and (100,)
# ─────────────────────────────────────────────────────────────────────────────

def step7_test_windows(
    test_df:         pd.DataFrame,
    rul_labels:      pd.DataFrame,
    keep_sensors:    list[str],
    sequence_length: int,
) -> tuple[np.ndarray, np.ndarray]:

    n_sensors  = len(keep_sensors)
    engine_ids = sorted(test_df["engine_id"].unique())
    n_engines  = len(engine_ids)

    test_sequences = np.zeros(
        (n_engines, sequence_length, n_sensors), dtype=np.float32
    )

    for idx, eid in enumerate(engine_ids):
        grp = (test_df[test_df["engine_id"] == eid]
               .sort_values("cycle")
               [keep_sensors]
               .values)                            # (T, 14)

        if len(grp) >= sequence_length:
            test_sequences[idx] = grp[-sequence_length:]
        else:
            # Left-pad short engines with zeros
            pad = sequence_length - len(grp)
            test_sequences[idx] = np.vstack([
                np.zeros((pad, n_sensors), dtype=np.float32),
                grp,
            ])

    test_rul = rul_labels["rul_at_cutoff"].values.astype(np.float32)

    print(f"[Step 7] Test sequences: {test_sequences.shape} | "
          f"Test RUL: {test_rul.shape}  "
          f"(range {int(test_rul.min())} → {int(test_rul.max())})")
    return test_sequences, test_rul


# ─────────────────────────────────────────────────────────────────────────────
# Step 8 — Save all arrays and print the final summary
# ─────────────────────────────────────────────────────────────────────────────

def step8_save_and_summarise(
    processed_path:   str,
    train_sequences:  np.ndarray,
    val_sequences:    np.ndarray,
    val_ruls:         np.ndarray,
    test_sequences:   np.ndarray,
    test_rul:         np.ndarray,
    n_train_engines:  int,
    n_val_engines:    int,
    n_healthy_fit:    int,
) -> None:

    out = Path(processed_path)
    out.mkdir(parents=True, exist_ok=True)

    np.save(out / "train_sequences.npy", train_sequences)
    np.save(out / "val_sequences.npy",   val_sequences)
    np.save(out / "val_ruls.npy",        val_ruls)
    np.save(out / "test_sequences.npy",  test_sequences)
    np.save(out / "test_rul.npy",        test_rul)

    print()
    print("=" * 62)
    print("  Preprocessing complete — leakage-free pipeline")
    print("=" * 62)
    print(f"  Train engines          : {n_train_engines}")
    print(f"  Val engines            : {n_val_engines}")
    print(f"  Healthy rows for scaler: {n_healthy_fit:,}  (train engines, RUL > threshold)")
    print()
    print(f"  train_sequences.npy    : {train_sequences.shape}")
    print(f"  val_sequences.npy      : {val_sequences.shape}")
    print(f"  val_ruls.npy           : {val_ruls.shape}")
    print(f"  test_sequences.npy     : {test_sequences.shape}")
    print(f"  test_rul.npy           : {test_rul.shape}")
    print()
    print(f"  scaler.pkl             : saved to {out / 'scaler.pkl'} ✓")
    print("=" * 62)


# ─────────────────────────────────────────────────────────────────────────────
# Main — orchestrates all steps in order
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    cfg  = load_config()
    data = cfg["data"]

    raw_path          = data["raw_path"]
    processed_path    = data["processed_path"]
    rul_cap           = data["rul_cap"]
    healthy_threshold = data["healthy_rul_threshold"]
    seq_len           = data["sequence_length"]
    drop_cols         = data["drop_sensors"]
    keep_sensors      = data["keep_sensors"]
    test_size         = data.get("test_split", 0.2)

    print("=" * 62)
    print("  NASA CMAPSS FD001 — Leakage-Free Preprocessing Pipeline")
    print("=" * 62)

    # 1 ── Load raw files
    train_raw, test_raw, rul_labels = step1_load_raw(raw_path)

    # 2 ── Add & cap RUL; drop constant sensors
    train_raw, test_raw = step2_add_rul_and_drop(
        train_raw, test_raw, rul_cap, drop_cols
    )

    # 3 ── Split training engines 80/20 by engine ID (not by row)
    train_df, val_df, train_ids, val_ids = step3_engine_split(
        train_raw, test_size=test_size, seed=42
    )

    # 4 ── Fit scaler on train-healthy rows; transform all three splits
    train_df, val_df, test_df, n_healthy = step4_scale(
        train_df, val_df, test_raw,
        keep_sensors, healthy_threshold, processed_path,
    )

    # 5 ── Sliding windows from train engines (healthy endpoint only)
    train_sequences = step5_train_windows(
        train_df, train_ids, keep_sensors, seq_len, healthy_threshold
    )

    # 6 ── Sliding windows from val engines (all windows + RUL labels)
    val_sequences, val_ruls = step6_val_windows(
        val_df, val_ids, keep_sensors, seq_len
    )

    # 7 ── Last-window per test engine + ground-truth RUL
    test_sequences, test_rul = step7_test_windows(
        test_df, rul_labels, keep_sensors, seq_len
    )

    # 8 ── Save everything and print summary
    step8_save_and_summarise(
        processed_path,
        train_sequences, val_sequences, val_ruls,
        test_sequences,  test_rul,
        n_train_engines=len(train_ids),
        n_val_engines=len(val_ids),
        n_healthy_fit=n_healthy,
    )


if __name__ == "__main__":
    main()
