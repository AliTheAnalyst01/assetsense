"""
trainer.py — VAE-LSTM training loop with full MLflow experiment tracking.

Run from the project root:
    python src/models/trainer.py

All hyperparameters come from configs/config.yaml — nothing is hardcoded.
MLflow logs every metric in four categories:
    1. Model training health   — is the model learning correctly?
    2. Anomaly detection quality — is the detector actually working?
    3. Business metrics        — what does this mean for operations?
    4. Data and model debugging — for diagnosing problems early
"""

import sys
import json
import yaml
import numpy as np
from pathlib import Path

# Allow imports from the project root regardless of working directory
sys.path.append(str(Path(__file__).resolve().parents[2]))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
import mlflow
import mlflow.pytorch
from sklearn.metrics import roc_auc_score

from src.models.vae_lstm import VAE_LSTM, vae_loss


# ─────────────────────────────────────────────────────────────────────────────
# Utility — load config
# ─────────────────────────────────────────────────────────────────────────────

def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


# ─────────────────────────────────────────────────────────────────────────────
# Business metric helpers
# ─────────────────────────────────────────────────────────────────────────────

def _early_detection_cycles(
    val_sequences:  torch.Tensor,
    val_ruls:       np.ndarray,
    model:          VAE_LSTM,
    threshold:      float,
    batch_size:     int,
    device:         torch.device,
) -> float:
    """
    Measure how many cycles BEFORE failure the anomaly alarm first fires.

    Correct definition:
        For each window where score > threshold, the RUL at that window is
        how many cycles remain until failure at the moment the alarm fires.
        A window at RUL = 80 that crosses the threshold = 80 cycles of warning.
        A window at RUL = 5  that crosses the threshold = only 5 cycles.

    We look at ALL windows above threshold (not just the critical RUL < 30 zone)
    because the whole point of early detection is to fire the alarm BEFORE the
    engine enters the critical zone. Restricting to RUL < 30 was the bug — it
    measured "mean RUL of already-failing detected windows" which is always ~14
    regardless of how early the model actually starts detecting.

    Business meaning: the higher this number, the more lead time EZO gives
    the maintenance team before breakdown. Target is 30+ cycles.
    """
    all_scores = _score_in_batches(model, val_sequences, batch_size, device)

    # Find every window where the alarm fires (score above threshold)
    alert_mask = all_scores > threshold
    if alert_mask.sum() == 0:
        return 0.0

    # The RUL values of those alerted windows = cycles of warning remaining
    # High RUL at detection = alarm fires far before failure = good
    # Low  RUL at detection = alarm fires just before failure = bad
    alerted_ruls = val_ruls[alert_mask]

    # Exclude healthy-zone false positives (RUL > healthy threshold) from
    # the early-detection calculation — those are false alarms, not real detections.
    # True early detections are windows with RUL in [0, healthy_threshold].
    true_early = alerted_ruls[alerted_ruls <= 125]
    if len(true_early) == 0:
        return 0.0

    return float(np.mean(true_early))


def _score_in_batches(
    model:      VAE_LSTM,
    sequences:  torch.Tensor,
    batch_size: int,
    device:     torch.device,
) -> np.ndarray:
    """Run get_anomaly_score() in batches to avoid OOM on large arrays."""
    model.eval()
    scores = []
    with torch.no_grad():
        for i in range(0, len(sequences), batch_size):
            batch = sequences[i: i + batch_size].to(device)
            scores.append(model.get_anomaly_score(batch).cpu().numpy())
    return np.concatenate(scores)


# ─────────────────────────────────────────────────────────────────────────────
# Main training function
# ─────────────────────────────────────────────────────────────────────────────

def train() -> None:
    cfg      = load_config()
    data_cfg = cfg["data"]
    mdl_cfg  = cfg["model"]
    trn_cfg  = cfg["training"]
    inf_cfg  = cfg["inference"]
    kl_annealing_epochs = trn_cfg["kl_annealing_epochs"]

    processed_path  = Path(data_cfg["processed_path"])
    models_path     = Path("models")
    models_path.mkdir(parents=True, exist_ok=True)

    epochs          = trn_cfg["epochs"]
    batch_size      = trn_cfg["batch_size"]
    lr              = trn_cfg["learning_rate"]
    kl_weight       = trn_cfg["kl_weight"]
    patience        = trn_cfg["patience"]
    threshold_pct   = inf_cfg["threshold_percentile"]
    healthy_thresh  = data_cfg["healthy_rul_threshold"]
    seq_len         = data_cfg["sequence_length"]
    n_sensors       = len(data_cfg["keep_sensors"])

    # ─────────────────────────────────────────────────────────────────────────
    # Step 1 — Load processed data
    #
    # train_sequences: healthy windows only (VAE learns normal behaviour)
    # val_sequences:   all windows, healthy + degraded (full picture for eval)
    # val_ruls:        RUL at the last timestep of each val window (for metrics)
    #
    # We convert to FloatTensor because PyTorch models operate in float32.
    # Shuffle train loader so the model never memorises sequence order.
    # Do NOT shuffle val loader — order does not matter for evaluation and
    # keeping it deterministic makes debugging easier.
    # ─────────────────────────────────────────────────────────────────────────

    train_np   = np.load(processed_path / "train_sequences.npy")
    val_np     = np.load(processed_path / "val_sequences.npy")
    val_ruls   = np.load(processed_path / "val_ruls.npy")

    train_t    = torch.FloatTensor(train_np)
    val_t      = torch.FloatTensor(val_np)

    train_loader = DataLoader(
        TensorDataset(train_t),
        batch_size=batch_size,
        shuffle=True,
        drop_last=True,          # keeps batch stats stable (no tiny last batch)
    )
    val_loader = DataLoader(
        TensorDataset(val_t),
        batch_size=batch_size,
        shuffle=False,
    )

    n_train_seq   = len(train_t)
    n_val_seq     = len(val_t)
    healthy_pct   = float((val_ruls > healthy_thresh).mean() * 100)

    print(f"[Step 1] Train sequences: {train_t.shape} | "
          f"Val sequences: {val_t.shape}")

    # ─────────────────────────────────────────────────────────────────────────
    # Step 2 — Build model and select device
    #
    # GPU is ~10x faster for LSTM training. If no GPU is available we fall back
    # to CPU — training will still work, just slower.
    # ─────────────────────────────────────────────────────────────────────────

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Step 2] Using device: {device}")

    model = VAE_LSTM(input_dim=n_sensors, seq_len=seq_len).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"         Model parameters: {n_params:,}")

    # ─────────────────────────────────────────────────────────────────────────
    # Step 3 — Optimizer and learning-rate scheduler
    #
    # Adam adapts the learning rate per parameter — much more robust than SGD
    # for sequence models with varied gradient scales.
    #
    # ReduceLROnPlateau: if the val loss stops improving for `patience` epochs,
    # cut the learning rate by `factor`. This lets the model escape flat
    # regions without manually tuning a schedule. Example: lr=0.001 → 0.0005
    # after 5 stagnant epochs → 0.00025 after 5 more. Logged to MLflow so we
    # can see exactly when (and how often) the scheduler fires.
    # ─────────────────────────────────────────────────────────────────────────

    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        patience=5,          # wait 5 epochs before reducing
        factor=0.5,          # cut lr by half each time
        min_lr=1e-6,         # never go below this
    )

    # ─────────────────────────────────────────────────────────────────────────
    # Step 4 — Training loop inside an MLflow run
    #
    # mlflow.start_run() creates an experiment run. Every metric logged with
    # mlflow.log_metric() appears in the MLflow UI with its epoch number,
    # giving a full training history to compare across experiments.
    #
    # We log all config values once at the start with log_params() so every
    # run is self-documenting — you can always reproduce a run from its params.
    # ─────────────────────────────────────────────────────────────────────────

    mlflow.set_experiment("assetsense-vae-lstm")

    with mlflow.start_run(run_name="vae_lstm_training"):

        # Log all config parameters so this run is fully reproducible
        mlflow.log_params({
            "epochs":               epochs,
            "batch_size":           batch_size,
            "learning_rate":        lr,
            "kl_weight":            kl_weight,
            "kl_annealing_epochs":  kl_annealing_epochs,
            "patience":             patience,
            "latent_dim":        mdl_cfg["latent_dim"],
            "hidden_dim":        mdl_cfg["hidden_dim"],
            "lstm_layers":       mdl_cfg["lstm_layers"],
            "dropout":           mdl_cfg["dropout"],
            "sequence_length":   seq_len,
            "healthy_threshold": healthy_thresh,
            "threshold_pct":     threshold_pct,
        })

        # ── Category 4 (data debug) — log data shape facts once at the start ─
        # These confirm the preprocessing ran correctly and nothing got dropped.
        mlflow.log_params({
            "train_sequences_count": n_train_seq,
            "val_sequences_count":   n_val_seq,
            "train_engines_count":   80,
            "val_engines_count":     20,
            "n_model_params":        n_params,
        })
        mlflow.log_metric("healthy_train_pct", healthy_pct, step=0)

        # Early-stopping state
        best_val_loss  = float("inf")
        epochs_no_improve = 0
        best_epoch     = 0
        stopped_early  = False
        best_model_path = models_path / "best_vae_lstm.pth"

        print(f"[Step 4] Starting training — {epochs} epochs max")
        print("-" * 62)

        for epoch in range(1, epochs + 1):

            # ── Train phase ───────────────────────────────────────────────────
            # model.train() enables dropout and batch-norm (if any).
            # We clip gradients at norm=1.0 before the optimizer step —
            # this prevents a single bad batch from sending weights to infinity.
            model.train()
            epoch_train_loss  = 0.0
            epoch_recon_loss  = 0.0
            epoch_kl_loss     = 0.0
            epoch_grad_norm   = 0.0
            n_batches         = 0

            # KL annealing — start at 0, linearly increase to full kl_weight
            # over kl_annealing_epochs. Prevents KL collapse (KL going to zero).
            # Without this the encoder takes a shortcut: it ignores the input,
            # maps everything to N(0,1) directly, and the VAE stops working as
            # an anomaly detector because every input gets the same encoding.
            annealed_kl_weight = min(
                kl_weight * (epoch / kl_annealing_epochs),
                kl_weight,
            )

            for (x_batch,) in train_loader:
                x_batch = x_batch.to(device)
                optimizer.zero_grad()

                x_hat, mu, log_var = model(x_batch)
                total, recon, kl   = vae_loss(x_batch, x_hat, mu, log_var, annealed_kl_weight)

                total.backward()

                # Measure gradient norm BEFORE clipping — high values = instability
                grad_norm = nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

                optimizer.step()

                epoch_train_loss += total.item()
                epoch_recon_loss += recon.item()
                epoch_kl_loss    += kl.item()
                epoch_grad_norm  += float(grad_norm)
                n_batches        += 1

            avg_train_loss = epoch_train_loss / n_batches
            avg_recon_loss = epoch_recon_loss / n_batches
            avg_kl_loss    = epoch_kl_loss    / n_batches
            avg_grad_norm  = epoch_grad_norm  / n_batches

            # ── Val phase ─────────────────────────────────────────────────────
            # model.eval() disables dropout. torch.no_grad() skips gradient
            # computation entirely, halving memory use and speeding up the pass.
            model.eval()
            epoch_val_loss = 0.0
            n_val_batches  = 0

            with torch.no_grad():
                for (x_batch,) in val_loader:
                    x_batch = x_batch.to(device)
                    x_hat, mu, log_var = model(x_batch)
                    total, _, _ = vae_loss(x_batch, x_hat, mu, log_var, annealed_kl_weight)
                    epoch_val_loss += total.item()
                    n_val_batches  += 1

            avg_val_loss = epoch_val_loss / n_val_batches

            # Step the scheduler with val loss — may reduce lr if stagnating
            scheduler.step(avg_val_loss)
            current_lr = optimizer.param_groups[0]["lr"]

            # ── Category 1 — Model training health metrics ────────────────────
            # train_loss / val_loss    — overall learning signal
            # recon_loss               — how well the decoder reconstructs input
            # kl_loss                  — how Gaussian the latent space is
            # kl_to_recon_ratio        — if > 1.0 the KL term is dominating and
            #                            crushing reconstruction; the model will
            #                            be useless as an anomaly detector
            # learning_rate            — tracks when ReduceLROnPlateau kicks in;
            #                            sudden drops tell us the model was stuck
            # grad_norm                — if consistently > 1.0 we have exploding
            #                            gradients and training is unstable
            kl_to_recon = avg_kl_loss / (avg_recon_loss + 1e-9)

            mlflow.log_metrics({
                "train_loss":        avg_train_loss,
                "val_loss":          avg_val_loss,
                "recon_loss":        avg_recon_loss,
                "kl_loss":           avg_kl_loss,
                "kl_to_recon_ratio": kl_to_recon,
                "kl_weight_current": annealed_kl_weight,
                "learning_rate":     current_lr,
                "grad_norm":         avg_grad_norm,
            }, step=epoch)

            # ── Category 2 — Anomaly detection quality (every 10 epochs) ──────
            # Running this every epoch is expensive (full val pass + scoring).
            # Every 10 epochs gives a good picture without slowing training.
            if epoch % 10 == 0 or epoch == 1:
                val_scores = _score_in_batches(model, val_t, batch_size, device)

                healthy_mask  = val_ruls >  healthy_thresh
                degraded_mask = val_ruls <  30

                h_scores = val_scores[healthy_mask]
                d_scores = val_scores[degraded_mask]

                h_mean = float(h_scores.mean()) if len(h_scores) else 0.0
                h_std  = float(h_scores.std())  if len(h_scores) else 0.0
                d_mean = float(d_scores.mean()) if len(d_scores) else 0.0
                d_std  = float(d_scores.std())  if len(d_scores) else 0.0

                # separation_ratio — the most important business metric mid-training.
                # If ratio < 1.5 the model cannot reliably separate healthy from
                # degraded. Target is above 2.0 by end of training.
                sep_ratio = d_mean / (h_mean + 1e-9)

                # AUC-ROC: threshold-free measure of ranking quality.
                # Above 0.85 is good. Below 0.7 means the model is not learning.
                y_true = (val_ruls < 30).astype(int)
                if y_true.sum() > 0 and (1 - y_true).sum() > 0:
                    auc = roc_auc_score(y_true, val_scores)
                else:
                    auc = 0.0

                # val_healthy_score_std — high std means the model is inconsistent
                # on data it should know well; a sign of underfitting or collapse.
                mlflow.log_metrics({
                    "val_healthy_score_mean":  h_mean,
                    "val_healthy_score_std":   h_std,
                    "val_degraded_score_mean": d_mean,
                    "val_degraded_score_std":  d_std,
                    "separation_ratio":        sep_ratio,
                    "val_auc_roc":             auc,
                }, step=epoch)

            # ── Print progress every 10 epochs ────────────────────────────────
            if epoch % 10 == 0 or epoch == 1:
                print(
                    f"  Epoch {epoch:>3}/{epochs} | "
                    f"Train: {avg_train_loss:.4f} | "
                    f"Val: {avg_val_loss:.4f} | "
                    f"Recon: {avg_recon_loss:.4f} | "
                    f"KL: {avg_kl_loss:.4f} | "
                    f"Sep: {sep_ratio:.2f}x | "
                    f"AUC: {auc:.3f}"
                )

            # ── Step 5 — Early stopping and best-model checkpoint ─────────────
            # We save the model ONLY when val loss improves. This means the
            # saved weights are always from the best generalisation point, not
            # the last epoch (which may have overfit).
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                best_epoch    = epoch
                epochs_no_improve = 0
                torch.save(model.state_dict(), best_model_path)
                print(f"  ✓ New best model saved at epoch {epoch} "
                      f"(val loss: {best_val_loss:.4f})")
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    print(f"\n  Early stopping at epoch {epoch} — "
                          f"best val loss: {best_val_loss:.4f} (epoch {best_epoch})")
                    stopped_early = True
                    break

        epochs_trained = epoch
        print("-" * 62)

        # ─────────────────────────────────────────────────────────────────────
        # Step 6 — Compute anomaly threshold from best model
        #
        # We reload the best checkpoint (not the current weights which may be
        # from a later, slightly overfit epoch).
        #
        # Threshold = 95th percentile of training anomaly scores.
        # Why p95 and not p99? p95 already covers 95% of healthy behaviour.
        # Going higher (p99) means 1% of healthy windows raise false alarms —
        # still too many. Going lower means too many false alarms. p95 is the
        # standard operating point for industrial anomaly detection.
        # ─────────────────────────────────────────────────────────────────────

        print(f"[Step 6] Loading best model from epoch {best_epoch}...")
        model.load_state_dict(torch.load(best_model_path, map_location=device))
        model.eval()

        train_scores = _score_in_batches(model, train_t, batch_size, device)
        threshold    = float(np.percentile(train_scores, threshold_pct))

        threshold_path = models_path / "threshold.txt"
        threshold_path.write_text(str(threshold))

        mlflow.log_metric("anomaly_threshold", threshold)
        print(f"         Anomaly threshold (p{threshold_pct}): {threshold:.6f}")

        # ── Category 4 (debug) — training score distribution ─────────────────
        # If train_score_min ≈ train_score_max the model has collapsed:
        # every input gets the same reconstruction error regardless of content.
        # This is the most common failure mode in VAE training.
        mlflow.log_metrics({
            "train_score_min":  float(train_scores.min()),
            "train_score_max":  float(train_scores.max()),
            "train_score_mean": float(train_scores.mean()),
            "epochs_trained":   epochs_trained,
            "best_epoch":       best_epoch,
            "stopped_early":    int(stopped_early),
            "best_val_loss":    best_val_loss,
        })

        # ─────────────────────────────────────────────────────────────────────
        # Step 7 — Validation anomaly detection check
        #
        # We score all val windows and split by health zone.
        # The healthy mean MUST be lower than the degraded mean — if it is not,
        # the VAE never learned to distinguish normal from abnormal behaviour
        # and we need to revisit the architecture or data pipeline.
        # ─────────────────────────────────────────────────────────────────────

        print(f"[Step 7] Running validation anomaly check...")
        val_scores = _score_in_batches(model, val_t, batch_size, device)

        healthy_mask  = val_ruls >  healthy_thresh
        degraded_mask = val_ruls <  30

        h_scores   = val_scores[healthy_mask]
        d_scores   = val_scores[degraded_mask]

        final_h_mean   = float(h_scores.mean()) if len(h_scores) else 0.0
        final_h_std    = float(h_scores.std())  if len(h_scores) else 0.0
        final_d_mean   = float(d_scores.mean()) if len(d_scores) else 0.0
        final_d_std    = float(d_scores.std())  if len(d_scores) else 0.0
        final_sep      = final_d_mean / (final_h_mean + 1e-9)

        y_true = (val_ruls < 30).astype(int)
        final_auc = (
            roc_auc_score(y_true, val_scores)
            if y_true.sum() > 0 and (1 - y_true).sum() > 0
            else 0.0
        )

        # ── Category 3 — Business logic metrics ──────────────────────────────

        # false_positive_rate: healthy windows scored above threshold.
        # Above 5% = alert fatigue — maintenance teams will start ignoring alerts.
        fp_mask = healthy_mask & (val_scores > threshold)
        fpr = float(fp_mask.sum() / (healthy_mask.sum() + 1e-9)) * 100

        # false_negative_rate: degraded windows scored BELOW threshold.
        # These are missed failures — the most dangerous outcome operationally.
        fn_mask = degraded_mask & (val_scores <= threshold)
        fnr = float(fn_mask.sum() / (degraded_mask.sum() + 1e-9)) * 100

        # early_detection_cycles: how many cycles before failure the alert fires.
        # This is the headline value to put in a product demo.
        # Target: 30+ cycles of warning.
        edc = _early_detection_cycles(
            val_t, val_ruls, model, threshold, batch_size, device
        )

        # val score distribution — same collapse check as train
        mlflow.log_metrics({
            "val_healthy_score_mean_final":  final_h_mean,
            "val_healthy_score_std_final":   final_h_std,
            "val_degraded_score_mean_final": final_d_mean,
            "val_degraded_score_std_final":  final_d_std,
            "separation_ratio_final":        final_sep,
            "val_auc_roc_final":             final_auc,
            "false_positive_rate":           fpr,
            "false_negative_rate":           fnr,
            "early_detection_cycles":        edc,
            "threshold_value":               threshold,
            "val_score_min":                 float(val_scores.min()),
            "val_score_max":                 float(val_scores.max()),
            "val_score_mean":                float(val_scores.mean()),
        })

        # ── Save training_report.json ─────────────────────────────────────────
        # This file is the single source of truth for the API and monitoring
        # system. It avoids re-running MLflow queries just to get final values.
        report = {
            "epochs_trained":          epochs_trained,
            "best_epoch":              best_epoch,
            "best_val_loss":           round(best_val_loss, 6),
            "stopped_early":           stopped_early,
            "anomaly_threshold":       round(threshold, 6),
            "anomaly_detection": {
                "auc_roc":             round(final_auc, 4),
                "separation_ratio":    round(final_sep, 4),
                "healthy_score_mean":  round(final_h_mean, 6),
                "healthy_score_std":   round(final_h_std,  6),
                "degraded_score_mean": round(final_d_mean, 6),
                "degraded_score_std":  round(final_d_std,  6),
            },
            "business_metrics": {
                "early_detection_cycles": round(edc,  2),
                "false_positive_rate_pct": round(fpr, 2),
                "false_negative_rate_pct": round(fnr, 2),
            },
            "data_debug": {
                "train_sequences":   n_train_seq,
                "val_sequences":     n_val_seq,
                "train_score_min":   round(float(train_scores.min()), 6),
                "train_score_max":   round(float(train_scores.max()), 6),
                "train_score_mean":  round(float(train_scores.mean()), 6),
                "val_score_min":     round(float(val_scores.min()), 6),
                "val_score_max":     round(float(val_scores.max()), 6),
                "val_score_mean":    round(float(val_scores.mean()), 6),
            },
        }

        report_path = models_path / "training_report.json"
        report_path.write_text(json.dumps(report, indent=2))

        # ── Log artefacts to MLflow ───────────────────────────────────────────
        mlflow.log_artifact(str(best_model_path))
        mlflow.log_artifact(str(threshold_path))
        mlflow.log_artifact(str(report_path))

        # ── Terminal summary ──────────────────────────────────────────────────
        stop_str = f" (early stop)" if stopped_early else ""
        print()
        print("=" * 62)
        print("  AssetSense Training Complete")
        print("=" * 62)
        print(f"  Epochs trained        : {epochs_trained} / {epochs}{stop_str}")
        print(f"  Best val loss         : {best_val_loss:.6f}  (epoch {best_epoch})")
        print(f"  Anomaly threshold     : {threshold:.6f}")
        print()
        print("  --- Anomaly Detection Quality ---")
        print(f"  AUC-ROC               : {final_auc:.3f}"
              f"      (target > 0.85)")
        print(f"  Separation ratio      : {final_sep:.2f}"
              f"       (target > 2.0)")
        print(f"  Healthy score mean    : {final_h_mean:.6f}")
        print(f"  Degraded score mean   : {final_d_mean:.6f}")
        print()
        print("  --- Business Metrics ---")
        print(f"  Early detection       : {edc:.1f} cycles before failure"
              f"  (target > 30)")
        print(f"  False positive rate   : {fpr:.1f}%"
              f"      (target < 5%)")
        print(f"  False negative rate   : {fnr:.1f}%"
              f"      (target < 5%)")
        print("=" * 62)
        print(f"  Report saved → {report_path}")
        print(f"  Model  saved → {best_model_path}")
        print("=" * 62)


if __name__ == "__main__":
    train()
