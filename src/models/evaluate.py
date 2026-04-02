"""
evaluate.py — Final test-set evaluation pipeline for VAE-LSTM anomaly detector.

Run from the project root:
    python src/models/evaluate.py

This is the quality gate before the API is built. The 100 test engines are
completely unseen — they were never used for training, validation, scaler
fitting, or threshold computation. Their scores represent the closest thing
to real production performance we can measure.

All settings come from configs/config.yaml. Threshold is read from
models/threshold.txt (set during training at the configured percentile).
"""

import sys
import json
import yaml
import numpy as np
import joblib
import matplotlib
matplotlib.use("Agg")   # headless — no display needed
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from scipy.stats import pearsonr
from sklearn.metrics import roc_auc_score

sys.path.append(str(Path(__file__).resolve().parents[2]))

import torch
from src.models.vae_lstm import VAE_LSTM
from src.models.trainer import _score_in_batches


# ─────────────────────────────────────────────────────────────────────────────
# Plot style — consistent dark theme across all plots
# ─────────────────────────────────────────────────────────────────────────────

plt.rcParams.update({
    "figure.facecolor":  "#0f0f1a",
    "axes.facecolor":    "#1a1a2e",
    "axes.edgecolor":    "#444466",
    "axes.labelcolor":   "#ccccdd",
    "xtick.color":       "#ccccdd",
    "ytick.color":       "#ccccdd",
    "text.color":        "#e0e0f0",
    "grid.color":        "#2a2a44",
    "grid.linestyle":    "--",
    "grid.alpha":        0.5,
    "figure.titlesize":  14,
    "axes.titlesize":    12,
    "axes.labelsize":    10,
    "legend.framealpha": 0.35,
    "legend.facecolor":  "#1a1a2e",
    "legend.edgecolor":  "#444466",
})

COLOR_HEALTHY   = "#00d4ff"   # blue-green — safe
COLOR_WARNING   = "#ffb347"   # orange    — watch
COLOR_DEGRADED  = "#ff6b6b"   # red       — danger
COLOR_THRESHOLD = "#ff6b9d"   # pink      — threshold line


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ─────────────────────────────────────────────────────────────────────────────
# Step 1 — Load all artefacts
#
# Everything needed for evaluation was produced during training and saved to
# disk. We never re-train or re-fit anything here — this is pure inference.
#
# test data is 100 completely unseen engines — the closest thing to real
# production data we have. They were withheld from every stage:
# training, validation, scaler fitting, and threshold computation.
# ─────────────────────────────────────────────────────────────────────────────

def step1_load(cfg: dict) -> dict:
    processed  = Path(cfg["data"]["processed_path"])
    models_dir = Path("models")
    n_sensors  = len(cfg["data"]["keep_sensors"])
    seq_len    = cfg["data"]["sequence_length"]

    # Load test arrays
    test_sequences = np.load(processed / "test_sequences.npy")   # (100, 30, 14)
    test_rul       = np.load(processed / "test_rul.npy")         # (100,)

    # Load trained model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = VAE_LSTM(input_dim=n_sensors, seq_len=seq_len)
    model.load_state_dict(
        torch.load(models_dir / "best_vae_lstm.pth", map_location=device)
    )
    model.to(device)
    model.eval()

    # Load threshold derived from training data at configured percentile
    threshold = float((models_dir / "threshold.txt").read_text().strip())

    # Load val-time metrics to compare against
    report = json.loads((models_dir / "training_report.json").read_text())

    print(f"[Step 1] Test engines: {len(test_rul)} | "
          f"RUL range: {int(test_rul.min())} → {int(test_rul.max())} | "
          f"Threshold: {threshold:.6f} | Device: {device}")

    return {
        "test_sequences": test_sequences,
        "test_rul":       test_rul,
        "model":          model,
        "device":         device,
        "threshold":      threshold,
        "report":         report,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Step 2 — Run inference on all 100 test engines
#
# Each score represents how abnormal the last 30 cycles of that engine look
# compared to what the model learned as healthy. The VAE was trained only on
# healthy windows — it reconstructs healthy patterns well (low error) and
# reconstructs degraded patterns poorly (high error = high anomaly score).
# ─────────────────────────────────────────────────────────────────────────────

def step2_score(artefacts: dict, batch_size: int) -> np.ndarray:
    test_t = torch.FloatTensor(artefacts["test_sequences"])
    scores = _score_in_batches(
        artefacts["model"], test_t,
        batch_size, artefacts["device"]
    )
    print(f"[Step 2] Scored {len(scores)} test engines — "
          f"min: {scores.min():.6f}, max: {scores.max():.6f}, "
          f"mean: {scores.mean():.6f}")
    return scores


# ─────────────────────────────────────────────────────────────────────────────
# Step 3 — Compute evaluation metrics
#
# We use the test_rul labels (from RUL_FD001.txt) to define ground truth:
#   healthy  = engine with RUL > 100  (still far from failure)
#   degraded = engine with RUL <  30  (close to failure)
#   middle   = engines in 30–100 (excluded from binary metrics — ambiguous zone)
#
# Note: test RUL values can exceed the 125 cap applied to training RUL.
# That is intentional — the test labels are unmodified ground truth.
# ─────────────────────────────────────────────────────────────────────────────

def step3_metrics(
    scores:    np.ndarray,
    test_rul:  np.ndarray,
    threshold: float,
    report:    dict,
    healthy_thresh: int,
) -> dict:

    healthy_mask  = test_rul >  healthy_thresh
    degraded_mask = test_rul <  30

    h_scores = scores[healthy_mask]
    d_scores = scores[degraded_mask]

    h_mean = float(h_scores.mean()) if len(h_scores) else 0.0
    d_mean = float(d_scores.mean()) if len(d_scores) else 0.0

    # test_auc_roc
    # Threshold-free measure — tells us how well the model RANKS degraded
    # above healthy regardless of threshold choice. A model that always scores
    # degraded engines higher than healthy ones gets AUC = 1.0.
    y_true = np.zeros(len(scores), dtype=int)
    y_true[healthy_mask]  = 0
    y_true[degraded_mask] = 1
    # Only evaluate on the clear-cut engines (skip the 30–100 ambiguous zone)
    clear_mask = healthy_mask | degraded_mask
    auc = roc_auc_score(y_true[clear_mask], scores[clear_mask])

    # test_separation_ratio
    sep_ratio = d_mean / (h_mean + 1e-9)

    # test_false_positive_rate
    # Healthy engines scored above threshold = false alarms.
    fpr = float((scores[healthy_mask] > threshold).mean() * 100) if healthy_mask.sum() else 0.0

    # test_false_negative_rate
    # Degraded engines scored below threshold = missed failures (the dangerous ones).
    fnr = float((scores[degraded_mask] <= threshold).mean() * 100) if degraded_mask.sum() else 0.0

    # test_score_correlation
    # Pearson correlation between anomaly score and inverse RUL (1 / RUL+1).
    # We use 1/(RUL+1) so that lower RUL maps to a higher target value,
    # making the expected direction positive: score should rise as RUL falls.
    # Should be strongly positive — if correlation < 0.5 the model is not
    # tracking degradation correctly, just flagging random outliers.
    inv_rul = 1.0 / (test_rul.astype(float) + 1.0)
    corr, corr_pval = pearsonr(scores, inv_rul)

    # generalisation_gap
    # Difference between val AUC (seen during training) and test AUC (unseen).
    # If this gap is above 0.05 the model overfit to the val engines and we
    # need to investigate — either more training data or stronger regularisation.
    val_auc = report["anomaly_detection"]["auc_roc"]
    gen_gap = val_auc - auc    # positive = val was better = some overfitting

    metrics = {
        "test_auc_roc":          round(auc,       4),
        "test_separation_ratio": round(sep_ratio,  4),
        "test_fpr":              round(fpr,        2),
        "test_fnr":              round(fnr,        2),
        "test_score_correlation":round(corr,       4),
        "test_corr_pvalue":      round(corr_pval,  6),
        "generalisation_gap":    round(gen_gap,    4),
        "test_healthy_mean":     round(h_mean,     6),
        "test_degraded_mean":    round(d_mean,     6),
        "n_healthy_engines":     int(healthy_mask.sum()),
        "n_degraded_engines":    int(degraded_mask.sum()),
        "n_ambiguous_engines":   int((~clear_mask).sum()),
    }

    print(f"[Step 3] AUC: {auc:.3f} | Sep: {sep_ratio:.2f}x | "
          f"FPR: {fpr:.1f}% | FNR: {fnr:.1f}% | "
          f"Corr: {corr:.3f} | Gap: {gen_gap:.4f}")
    return metrics


# ─────────────────────────────────────────────────────────────────────────────
# Step 4 — Plots
#
# Three visualisations saved to models/evaluation_plots/.
# We never call plt.show() — this runs headless in CI/server environments.
# ─────────────────────────────────────────────────────────────────────────────

def step4_plots(
    scores:    np.ndarray,
    test_rul:  np.ndarray,
    threshold: float,
    out_dir:   Path,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)

    healthy_mask  = test_rul > 100
    warning_mask  = (test_rul >= 30) & (test_rul <= 100)
    degraded_mask = test_rul < 30

    # ── Plot 1 — Anomaly score vs RUL scatter ─────────────────────────────────
    # We expect to see scores rising as RUL falls — this plot shows whether
    # the model tracks degradation as a continuous process, not just a binary
    # switch at the last moment.
    fig, ax = plt.subplots(figsize=(11, 6))
    fig.suptitle(
        "Anomaly Score vs Remaining Useful Life — 100 Test Engines",
        fontweight="bold",
    )

    for mask, color, label in [
        (healthy_mask,  COLOR_HEALTHY,  "Healthy (RUL > 100)"),
        (warning_mask,  COLOR_WARNING,  "Warning (30 ≤ RUL ≤ 100)"),
        (degraded_mask, COLOR_DEGRADED, "Degraded (RUL < 30)"),
    ]:
        if mask.sum():
            ax.scatter(
                test_rul[mask], scores[mask],
                color=color, alpha=0.85, s=60, edgecolors="#0f0f1a", linewidths=0.5,
                label=f"{label}  (n={mask.sum()})",
                zorder=3,
            )

    ax.axhline(threshold, color=COLOR_THRESHOLD, linewidth=2,
               linestyle="--", label=f"Threshold = {threshold:.4f}", zorder=4)
    ax.set_xlabel("True Remaining Useful Life (cycles)")
    ax.set_ylabel("Anomaly Score (reconstruction error)")
    ax.legend(loc="upper right")
    ax.grid(True)
    plt.tight_layout()
    p1 = out_dir / "anomaly_score_vs_rul.png"
    fig.savefig(p1, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"[Step 4] Saved {p1.name}")

    # ── Plot 2 — Score distribution: healthy vs degraded ─────────────────────
    # The two distributions should have minimal overlap. Large overlap means
    # the model cannot separate the two health states reliably — the threshold
    # would sit in a densely populated region and both FPR and FNR would be high.
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.suptitle(
        "Anomaly Score Distribution — Healthy vs Degraded",
        fontweight="bold",
    )

    common_kw = dict(bins=20, alpha=0.65, edgecolor="#0f0f1a", linewidth=0.5)
    ax.hist(scores[healthy_mask],  color=COLOR_HEALTHY,  label=f"Healthy  (n={healthy_mask.sum()})",  **common_kw)
    ax.hist(scores[degraded_mask], color=COLOR_DEGRADED, label=f"Degraded (n={degraded_mask.sum()})", **common_kw)
    ax.axvline(threshold, color=COLOR_THRESHOLD, linewidth=2,
               linestyle="--", label=f"Threshold = {threshold:.4f}")
    ax.set_xlabel("Anomaly Score")
    ax.set_ylabel("Number of Engines")
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    p2 = out_dir / "score_distribution.png"
    fig.savefig(p2, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"         Saved {p2.name}")

    # ── Plot 3 — Box plot by RUL zone ─────────────────────────────────────────
    # Scores should increase as the RUL zone decreases — this validates that
    # the model detects gradual degradation, not just sudden failure at the end.
    # If the boxes for RUL 60–90 and RUL 0–30 look identical, the model only
    # fires late and gives no useful early warning.
    zone_edges  = [0, 30, 60, 90, 125, int(test_rul.max()) + 1]
    zone_labels = ["0–30\n(Critical)", "30–60\n(Degraded)",
                   "60–90\n(Warning)", "90–125\n(Healthy)",
                   ">125\n(Very healthy)"]

    zone_data = []
    zone_used = []
    for i in range(len(zone_edges) - 1):
        lo, hi = zone_edges[i], zone_edges[i + 1]
        mask = (test_rul >= lo) & (test_rul < hi)
        if mask.sum() > 0:
            zone_data.append(scores[mask])
            zone_used.append(f"{zone_labels[i]}\n(n={mask.sum()})")

    # Colour each box by health level (reversed — first box is most degraded)
    n_zones = len(zone_data)
    box_colors = [COLOR_DEGRADED, COLOR_DEGRADED, COLOR_WARNING,
                  COLOR_HEALTHY, COLOR_HEALTHY][:n_zones]

    fig, ax = plt.subplots(figsize=(10, 6))
    fig.suptitle(
        "Anomaly Score by RUL Zone — Degradation Gradient Check",
        fontweight="bold",
    )

    bp = ax.boxplot(
        zone_data,
        patch_artist=True,
        medianprops=dict(color="#ffffff", linewidth=2),
        whiskerprops=dict(color="#888899"),
        capprops=dict(color="#888899"),
        flierprops=dict(marker="o", markersize=4,
                        markerfacecolor="#ffb347", alpha=0.5),
    )
    for patch, color in zip(bp["boxes"], box_colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.7)

    ax.axhline(threshold, color=COLOR_THRESHOLD, linewidth=2,
               linestyle="--", label=f"Threshold = {threshold:.4f}")
    ax.set_xticklabels(zone_used)
    ax.set_xlabel("RUL Zone")
    ax.set_ylabel("Anomaly Score")
    ax.legend()
    ax.grid(True, axis="y")
    plt.tight_layout()
    p3 = out_dir / "rul_vs_score_by_zone.png"
    fig.savefig(p3, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"         Saved {p3.name}")


# ─────────────────────────────────────────────────────────────────────────────
# Step 5 — Val vs test comparison table
#
# Comparing val metrics (from training_report.json) against test metrics lets
# us catch overfitting: if the model saw val engines indirectly during training
# (e.g. through threshold tuning), test will be worse. A gap > 0.05 on AUC
# or separation ratio is a red flag requiring investigation.
# ─────────────────────────────────────────────────────────────────────────────

def step5_comparison(metrics: dict, report: dict) -> None:
    val_auc = report["anomaly_detection"]["auc_roc"]
    val_sep = report["anomaly_detection"]["separation_ratio"]
    val_fpr = report["business_metrics"]["false_positive_rate_pct"]
    val_fnr = report["business_metrics"]["false_negative_rate_pct"]

    WARN = "  ⚠"   # flag when test is meaningfully worse than val

    def flag(test_val, val_val, higher_is_better=True, tol=0.05):
        if higher_is_better:
            return WARN if (val_val - test_val) > tol else ""
        else:
            return WARN if (test_val - val_val) > tol else ""

    print()
    print("  Metric                      Val       Test      Status")
    print("  " + "-" * 54)
    print(f"  AUC-ROC                  {val_auc:>7.3f}   {metrics['test_auc_roc']:>7.3f}"
          f"{flag(metrics['test_auc_roc'], val_auc)}")
    print(f"  Separation ratio         {val_sep:>7.2f}   {metrics['test_separation_ratio']:>7.2f}"
          f"{flag(metrics['test_separation_ratio'], val_sep)}")
    print(f"  False positive rate      {val_fpr:>6.1f}%   {metrics['test_fpr']:>6.1f}%"
          f"{flag(metrics['test_fpr'], val_fpr, higher_is_better=False)}")
    print(f"  False negative rate      {val_fnr:>6.1f}%   {metrics['test_fnr']:>6.1f}%"
          f"{flag(metrics['test_fnr'], val_fnr, higher_is_better=False)}")
    print(f"  Score-RUL correlation      {'n/a':>5}   {metrics['test_score_correlation']:>7.3f}")
    print(f"  Generalisation gap         {'n/a':>5}   {metrics['generalisation_gap']:>7.4f}"
          f"{WARN if metrics['generalisation_gap'] > 0.05 else ''}")


# ─────────────────────────────────────────────────────────────────────────────
# Step 6 — Update training_report.json with test metrics
#
# The API /health endpoint reads this file. Adding the test_evaluation section
# means the API reports real unbiased performance — not val metrics which the
# threshold computation was aware of.
# ─────────────────────────────────────────────────────────────────────────────

def step6_update_report(
    report:    dict,
    metrics:   dict,
    models_dir: Path,
) -> None:
    report["test_evaluation"] = {
        "auc_roc":             metrics["test_auc_roc"],
        "separation_ratio":    metrics["test_separation_ratio"],
        "false_positive_rate": metrics["test_fpr"],
        "false_negative_rate": metrics["test_fnr"],
        "score_rul_correlation": metrics["test_score_correlation"],
        "generalisation_gap":  metrics["generalisation_gap"],
        "healthy_score_mean":  metrics["test_healthy_mean"],
        "degraded_score_mean": metrics["test_degraded_mean"],
        "n_healthy_engines":   metrics["n_healthy_engines"],
        "n_degraded_engines":  metrics["n_degraded_engines"],
        "n_ambiguous_engines": metrics["n_ambiguous_engines"],
    }
    (models_dir / "training_report.json").write_text(
        json.dumps(report, indent=2)
    )
    print(f"[Step 6] training_report.json updated with test_evaluation section")


# ─────────────────────────────────────────────────────────────────────────────
# Step 7 — Final summary and verdict
#
# PASS criteria (all must hold):
#   AUC > 0.85         — model reliably ranks degraded above healthy
#   gen_gap < 0.05     — no meaningful overfitting to val engines
#   correlation > 0.5  — model tracks degradation as a continuous signal
# ─────────────────────────────────────────────────────────────────────────────

def step7_summary(metrics: dict, report: dict) -> bool:
    val_auc = report["anomaly_detection"]["auc_roc"]
    val_sep = report["anomaly_detection"]["separation_ratio"]
    val_fpr = report["business_metrics"]["false_positive_rate_pct"]
    val_fnr = report["business_metrics"]["false_negative_rate_pct"]

    auc    = metrics["test_auc_roc"]
    sep    = metrics["test_separation_ratio"]
    fpr    = metrics["test_fpr"]
    fnr    = metrics["test_fnr"]
    corr   = metrics["test_score_correlation"]
    gap    = metrics["generalisation_gap"]
    thresh = report["anomaly_threshold"]

    passes = auc >= 0.85 and gap < 0.05 and corr >= 0.5
    verdict_line = (
        "PASS  Model is ready for API deployment"
        if passes else
        "FAIL  Model needs attention before deployment"
    )

    step5_comparison(metrics, report)

    print()
    print("=" * 62)
    print("  AssetSense — Test Set Evaluation (100 unseen engines)")
    print("=" * 62)
    print(f"  --- Model Quality ---")
    print(f"  Test AUC-ROC          : {auc:.3f}     (val: {val_auc:.3f})")
    print(f"  Test separation ratio : {sep:.2f}      (val: {val_sep:.2f})")
    print(f"  Generalisation gap    : {gap:.4f}    (target < 0.05)")
    print()
    print(f"  --- Threshold Performance (threshold = {thresh:.6f}) ---")
    print(f"  False positive rate   : {fpr:.1f}%      (val: {val_fpr:.1f}%)")
    print(f"  False negative rate   : {fnr:.1f}%      (val: {val_fnr:.1f}%)")
    print()
    print(f"  --- Degradation Tracking ---")
    print(f"  Score-RUL correlation : {corr:.3f}     (target > 0.5)")
    print()
    print(f"  --- Verdict ---")
    print(f"  [{verdict_line}]")
    print("=" * 62)

    return passes


# ─────────────────────────────────────────────────────────────────────────────
# Main — runs all steps in order
# ─────────────────────────────────────────────────────────────────────────────

def evaluate() -> bool:
    cfg            = load_config()
    batch_size     = cfg["training"]["batch_size"]
    healthy_thresh = cfg["data"]["healthy_rul_threshold"]
    models_dir     = Path("models")
    plots_dir      = models_dir / "evaluation_plots"

    print("=" * 62)
    print("  AssetSense — Evaluation Pipeline")
    print("=" * 62)

    # 1 — Load artefacts
    artefacts = step1_load(cfg)

    # 2 — Score all 100 test engines
    scores = step2_score(artefacts, batch_size)

    # 3 — Compute metrics
    metrics = step3_metrics(
        scores,
        artefacts["test_rul"],
        artefacts["threshold"],
        artefacts["report"],
        healthy_thresh,
    )

    # 4 — Save plots
    step4_plots(scores, artefacts["test_rul"], artefacts["threshold"], plots_dir)

    # 5 + 7 — Comparison table + final summary (printed together)
    passed = step7_summary(metrics, artefacts["report"])

    # 6 — Persist test metrics into the report (after printing, so errors don't suppress output)
    step6_update_report(artefacts["report"], metrics, models_dir)

    return passed


if __name__ == "__main__":
    passed = evaluate()
    sys.exit(0 if passed else 1)
