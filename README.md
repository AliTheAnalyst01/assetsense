# AssetSense — VAE-LSTM Equipment Health Monitoring

AssetSense is an end-to-end predictive maintenance system that detects equipment degradation before it leads to failure. It uses a **Variational Autoencoder with LSTM** (VAE-LSTM) trained exclusively on healthy sensor data. When a machine starts behaving differently from what it learned as "normal", reconstruction error spikes — and that spike is your anomaly alarm.

The model is trained on the **NASA CMAPSS FD001** turbofan engine dataset and achieves real-time inference through a FastAPI service monitored by Prometheus and Grafana.

---

## Table of Contents

- [Why This Architecture?](#why-this-architecture)
- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Pipeline Overview](#pipeline-overview)
- [Model Architecture — VAE-LSTM](#model-architecture--vae-lstm)
- [Loss Function — Deep Dive](#loss-function--deep-dive)
- [All Hyperparameters Explained](#all-hyperparameters-explained)
- [Metrics — What They Mean and Why They Matter](#metrics--what-they-mean-and-why-they-matter)
- [Business Metrics](#business-metrics)
- [Quick Start](#quick-start)
- [API Reference](#api-reference)
- [Monitoring Stack](#monitoring-stack)
- [Using This Repo as a Benchmark](#using-this-repo-as-a-benchmark)

---

## Why This Architecture?

Most anomaly detection approaches require labelled failure data — you need examples of broken engines to train a classifier. In the real world, failures are rare, labels are expensive, and the failure mode you care about may have never happened before.

**The VAE approach solves this by learning what "normal" looks like instead of what "broken" looks like.**

- Train only on healthy data. No failure labels needed.
- At inference, run the engine's latest sensor window through the model.
- If the reconstruction error is high, the current state is outside the learned normal distribution — that is your anomaly signal.

The LSTM component handles the temporal structure of sensor sequences: it processes 30 consecutive cycles at once, giving the model memory of the recent trajectory rather than just a snapshot.

---

## Project Structure

```
assetsense/
├── configs/
│   └── config.yaml              # all hyperparameters — one source of truth
├── data/
│   ├── raw/CMaps/               # NASA CMAPSS FD001 raw .txt files
│   └── processed/               # generated .npy arrays + scaler.pkl
├── docker/
│   ├── Dockerfile
│   ├── docker-compose.yml       # api + prometheus + grafana
│   └── prometheus.yml
├── models/                      # generated: best_vae_lstm.pth, threshold.txt, training_report.json
├── notebooks/
│   └── 01_eda.ipynb             # exploratory data analysis
├── src/
│   ├── data/
│   │   └── preprocess.py        # 8-step leakage-free preprocessing pipeline
│   ├── models/
│   │   ├── vae_lstm.py          # model architecture + loss function
│   │   ├── trainer.py           # training loop + MLflow tracking
│   │   └── evaluate.py          # test-set evaluation + plots
│   └── api/
│       └── main.py              # FastAPI inference service + Prometheus metrics
└── pyproject.toml
```

---

## Dataset

**NASA CMAPSS FD001** — Turbofan Engine Degradation Simulation

| Property | Value |
|---|---|
| Source | NASA Prognostics Data Repository |
| Subset | FD001 (single operating condition, single fault mode) |
| Training engines | 100 engines run to failure |
| Test engines | 100 engines, truncated at an unknown point before failure |
| Sensors | 21 raw sensor readings per cycle |
| Cycles per engine | Varies — engines fail between ~130 and ~360 cycles |

Each row in the dataset represents one engine at one cycle with 21 sensor readings plus 3 operational settings. The dataset simulates a fleet of turbofan engines, each starting healthy and gradually degrading until failure.

### Sensors Dropped vs Kept

7 sensors are dropped before training because they have **zero variance** — they are simulation constants, not real measurements:

| Dropped (constant) | Kept (informative) |
|---|---|
| s1, s5, s6, s10, s16, s18, s19 | s2, s3, s4, s7, s8, s9, s11, s12, s13, s14, s15, s17, s20, s21 |

This leaves **14 informative sensor channels** — the model's input dimension.

---

## Pipeline Overview

```
Raw CMAPSS .txt files
        │
        ▼
1. Load raw data (train + test + RUL labels)
        │
        ▼
2. Add RUL column, cap at 125, drop constant sensors
        │
        ▼
3. Engine-ID split  ──→  80 train engines / 20 val engines
        │                (zero window-overlap between splits)
        ▼
4. Fit MinMaxScaler on healthy train rows only → transform all splits
        │
        ▼
5. Sliding windows (train, healthy endpoint only) → train_sequences.npy
        │
        ▼
6. Sliding windows (val, ALL windows + RUL labels) → val_sequences.npy + val_ruls.npy
        │
        ▼
7. Last-30-cycle window per test engine → test_sequences.npy + test_rul.npy
        │
        ▼
        ├── Train VAE-LSTM on train_sequences.npy
        │       │
        │       ▼
        │   Compute anomaly threshold (p95 of train scores)
        │       │
        │       ▼
        │   Evaluate on val + test → training_report.json
        │
        ▼
FastAPI /predict → accepts 30×14 raw sensor window → returns health status
        │
        ▼
Prometheus scrapes /metrics → Grafana dashboard
```

---

## Model Architecture — VAE-LSTM

```
Input: (batch, 30 timesteps, 14 sensors)
          │
          ▼
   ┌─────────────────────────────────────┐
   │          LSTMEncoder                │
   │  LSTM (2 layers, hidden=64)         │
   │  Takes last hidden state            │
   │    fc_mu      → mu      (batch, 16) │
   │    fc_log_var → log_var (batch, 16) │
   └─────────────────────────────────────┘
          │
          ▼  Reparameterization trick
          z = mu + eps × std   (eps ~ N(0,1))
          │
          ▼
   ┌──────────────────────────────────────────────────┐
   │               LSTMDecoder                        │
   │  fc_expand: (batch,16) → (batch,64)              │
   │  Repeat 30 times: (batch, 30, 64)                │
   │  LSTM (2 layers, hidden=64)                      │
   │  fc_out: (batch, 30, 64) → (batch, 30, 14)       │
   │  Sigmoid: clamp output to (0, 1)                 │
   └──────────────────────────────────────────────────┘
          │
          ▼
Output: x_hat (batch, 30, 14)  ← reconstructed sensor sequence
```

### Key Concepts

**Latent Space (`mu` and `log_var`)**

The encoder compresses the 30×14 input into just 16 numbers. Instead of a single point, it produces a *Gaussian distribution* in that 16-dimensional space:
- `mu` — where this window sits in latent space (the best estimate)
- `log_var` — how uncertain the encoder is about that location (log of variance)

Healthy windows should cluster together in latent space. Degraded windows land in a different region — the farther away, the higher the reconstruction error.

We use `log_var` (log of variance) instead of variance directly because log_var is unconstrained (can be any real number), which makes gradient-based optimization easier. The variance must be positive, which is hard to enforce directly but easy via `exp(log_var)`.

**Reparameterization Trick**

The naive way to sample from `N(mu, std)` is not differentiable — a random sampling node blocks gradient flow, so the encoder would never learn.

The trick: instead of sampling `z` directly, we write:
```
z = mu + eps × std    where eps ~ N(0, 1)
```

Now `z` is a deterministic function of `mu` and `std`. Gradients flow back through both of them to the encoder. The randomness is isolated in `eps`, which is sampled from outside the computation graph.

**Why Sigmoid on the Decoder Output?**

The preprocessing step uses MinMaxScaler, which maps all sensor values to `[0, 1]`. The decoder must output values in the same range for the MSE loss to be meaningful. Sigmoid squashes any real number to `(0, 1)`.

**Anomaly Score at Inference**

At inference time we use `mu` directly (no sampling) for deterministic, stable scores:
```python
x_hat = decoder(mu)                       # deterministic reconstruction
score = mean((x - x_hat)²)               # MSE averaged over time and sensors
```
Low score → the window looks normal → healthy.
High score → the model cannot reconstruct it → anomaly.

---

## Loss Function — Deep Dive

The VAE loss combines two terms:

```
total_loss = reconstruction_loss + kl_weight × kl_loss
```

### Reconstruction Loss

```python
recon_loss = MSE(x_hat, x)   # mean over batch, timesteps, sensors
```

Measures how well the decoder reproduced the input. If this alone were minimised, the encoder would learn to memorise every input as a unique latent point — the latent space would become a lookup table and the model would be useless for anomaly detection.

### KL Divergence Loss

```python
kl_loss = -0.5 × mean(1 + log_var - mu² - exp(log_var))
```

This is the **closed-form KL divergence** between the encoder's output distribution `N(mu, exp(log_var))` and a standard Normal `N(0, 1)`.

Breaking down each term:

| Term | Effect |
|---|---|
| `+1` | Baseline constant from the formula |
| `+log_var` | Rewards small log-variance (keeps the distribution tight) |
| `-mu²` | Penalises means far from zero (keeps the latent space centred) |
| `-exp(log_var)` | Penalises large variance (prevents the encoder from cheating) |

**Why is this needed?**

Without the KL term, the encoder can perfectly memorise every training example by placing each one at a unique point with near-zero variance. The latent space becomes disjoint clusters. When a test window arrives at a never-seen point, the decoder has no idea what to reconstruct — not because the engine is degraded, but because the model overfit. The KL term regularises the latent space into a smooth, connected manifold where interpolation is meaningful.

### KL Annealing

If the full KL weight is applied from epoch 1, the model learns a shortcut early on: it maps every input to approximately `N(0, 1)` and ignores the actual input content. Reconstruction never learns. This is called **KL collapse**.

The fix is to linearly ramp the KL weight from 0 to its target over the first `kl_annealing_epochs` epochs:
```
annealed_kl_weight = min(kl_weight × (epoch / kl_annealing_epochs), kl_weight)
```

During the ramp phase, the model is forced to focus on reconstruction first. Once reconstruction is established, the KL term gradually regularises the latent space.

---

## All Hyperparameters Explained

### Data (`configs/config.yaml → data`)

| Parameter | Value | What it controls |
|---|---|---|
| `sequence_length` | 30 | Sliding window size in cycles. The model sees 30 consecutive sensor readings as one input. Too short: not enough context to distinguish normal variance from real drift. Too long: includes too much history and the signal gets diluted. |
| `rul_cap` | 125 | Maximum RUL value kept for training labels. Engines at RUL=300 and RUL=200 produce nearly identical sensor readings — both are perfectly healthy. Capping removes the meaningless distinction and focuses the model's capacity on the degradation zone where readings actually change. |
| `healthy_rul_threshold` | 100 | RUL above which a window is labelled "healthy". Only windows whose last cycle has RUL > 100 are included in training. This boundary defines what the VAE is taught to reconstruct as "normal". |
| `test_split` | 0.2 | Fraction of training engines held out for validation (20 engines). Split by engine ID, not by row — see Leakage Prevention below. |
| `drop_sensors` | s1,s5,s6,s10,s16,s18,s19 | Sensors with zero variance across all engines — simulation constants, not real measurements. Including them adds noise and wastes model capacity. |
| `keep_sensors` | s2–s21 (14 sensors) | The 14 sensors that vary across engines and carry real health information. |

### Model (`configs/config.yaml → model`)

| Parameter | Value | What it controls |
|---|---|---|
| `latent_dim` | 16 | Dimensionality of the latent space (size of `mu` and `log_var`). Too small: can't capture all variation in healthy behaviour, reconstruction degrades. Too large: the model can memorise patterns without generalising, anomaly signal weakens. 16 is a practical choice for 14 input sensors over 30 timesteps. |
| `hidden_dim` | 64 | Number of units in each LSTM hidden state. Controls how much the LSTM can "remember" from earlier in the sequence. 64 gives enough capacity without overfitting on ~100 training engines. |
| `lstm_layers` | 2 | Number of stacked LSTM layers. More layers can model more complex temporal dependencies. 2 layers is a standard starting point for sequence anomaly detection — deeper networks rarely help unless the dataset is very large. |
| `dropout` | 0.2 | Fraction of LSTM units randomly zeroed during training (only active with >1 layer). Prevents any single unit from becoming essential — forces the network to learn redundant representations, which generalises better. Applied between LSTM layers, not on the input or output. |

### Training (`configs/config.yaml → training`)

| Parameter | Value | What it controls |
|---|---|---|
| `epochs` | 100 | Maximum training iterations over the full dataset. Early stopping usually kicks in before this limit. |
| `batch_size` | 256 | Number of windows processed in one gradient update. Larger batches give more stable gradient estimates. 256 fits comfortably in GPU memory for this input size. |
| `learning_rate` | 0.001 | Initial step size for the Adam optimiser. Adam adapts per-parameter learning rates — 0.001 is Adam's standard starting point and rarely needs changing for this class of problem. |
| `kl_weight` | 0.5 | Final weight of the KL term in the combined loss. Controls the trade-off between reconstruction accuracy (low kl_weight) and latent space smoothness (high kl_weight). 0.5 means "reconstruction is twice as important as regularisation". |
| `patience` | 15 | Early stopping patience: number of epochs with no validation loss improvement before training stops. Prevents overfitting by stopping as soon as the model stops generalising. |
| `kl_annealing_epochs` | 20 | Number of epochs over which the KL weight linearly ramps from 0 to `kl_weight`. Prevents KL collapse in the early training phase — see Loss Function section above. |

### Inference (`configs/config.yaml → inference`)

| Parameter | Value | What it controls |
|---|---|---|
| `threshold_percentile` | 95 | The anomaly threshold is set at the 95th percentile of training scores. Any new window scoring above this is flagged. Choosing p95 means 5% of healthy training windows would trigger a false alarm — the standard operating point for industrial anomaly detection. Higher (p99) gives fewer false alarms but misses more early degradation. |
| `health_levels.healthy` | [0.0, 0.3] | Normalised score range classified as healthy. Score = raw_error / threshold, so score=1.0 means exactly at the threshold. |
| `health_levels.warning` | [0.3, 0.7] | Score is elevated but below the threshold — worth monitoring. |
| `health_levels.critical` | [0.7, 1.0] | Score is at or beyond the threshold — alert. |

---

## Metrics — What They Mean and Why They Matter

### Training Health Metrics (logged every epoch)

| Metric | Good value | What it tells you |
|---|---|---|
| `train_loss` | Decreasing | The combined VAE loss on training data. Should decrease steadily. A plateau followed by a sudden drop is the scheduler cutting the learning rate. |
| `val_loss` | Decreasing, close to train_loss | If val_loss rises while train_loss falls, the model is overfitting. |
| `recon_loss` | Low | How well the decoder reconstructs the input. This is the actual anomaly signal — if this is not learning, the model cannot detect anything. |
| `kl_loss` | Moderate, non-zero | How Gaussian the latent space is. Should be non-zero. If it goes to exactly 0, the encoder has collapsed and is ignoring the input entirely. |
| `kl_to_recon_ratio` | < 1.0 | If the KL term dominates (ratio > 1.0), reconstruction is being crushed. The model will produce a smooth latent space but terrible anomaly scores. |
| `grad_norm` | ≤ 1.0 after clipping | Gradient magnitude before clipping. Consistently high values indicate instability — the model is taking huge steps and may diverge. |
| `learning_rate` | Decreasing over time | Tracks when ReduceLROnPlateau fires. Sudden drops mean the model was stuck on a plateau and the scheduler intervened. |

### Anomaly Detection Quality (logged every 10 epochs)

| Metric | Target | What it tells you |
|---|---|---|
| `val_healthy_score_mean` | Low | Mean reconstruction error on windows from engines still in the healthy zone (RUL > 100). This is the baseline the VAE learned to reconstruct. |
| `val_degraded_score_mean` | High | Mean reconstruction error on windows from engines close to failure (RUL < 30). Should be clearly higher than healthy mean. |
| `separation_ratio` | > 2.0 | `degraded_mean / healthy_mean`. A ratio below 1.5 means the model cannot reliably separate the two states. A ratio above 3.0 means very clean separation. |
| `val_auc_roc` | > 0.85 | Area Under the ROC Curve — a threshold-free measure of ranking quality. AUC=1.0 means every degraded engine scores higher than every healthy engine. AUC=0.5 means the model is random. Does not depend on the threshold choice, so it measures the model's fundamental discriminative power. |

### Final Test Evaluation Metrics

| Metric | Target | What it tells you |
|---|---|---|
| `test_auc_roc` | > 0.85 | AUC on the 100 completely unseen test engines. This is the most honest measure of real-world performance. |
| `generalisation_gap` | < 0.05 | `val_auc - test_auc`. If this is large, the model saw the val engines indirectly during training (e.g. through threshold tuning on val scores) and overfit to them. A gap below 0.05 indicates the model generalises to truly new engines. |
| `test_score_correlation` | > 0.5 | Pearson correlation between anomaly score and `1/(RUL+1)`. We use the inverse because lower RUL should produce higher score — so the expected correlation is positive. A high correlation means the model tracks degradation as a continuous gradient, not just a binary switch at the last cycle before failure. |

---

## Business Metrics

These are the metrics a maintenance team or product stakeholder would care about — not the ML quality, but the operational impact.

### False Positive Rate (FPR)

```
FPR = (healthy windows scored above threshold) / (total healthy windows) × 100
```

**Target: < 5%**

A false positive is an alert fired on a healthy engine. Above 5%, maintenance teams start experiencing **alert fatigue** — they see so many false alarms that they begin ignoring alerts entirely. When a real failure then triggers an alert, it gets ignored too. This is the most common operational failure mode for anomaly detection systems.

### False Negative Rate (FNR)

```
FNR = (degraded windows scored below threshold) / (total degraded windows) × 100
```

**Target: < 5%**

A false negative is a missed failure — the engine was close to breaking down and the system said nothing. This is the operationally dangerous outcome: unplanned downtime, safety risk, or catastrophic failure. FNR is harder to improve than FPR because the threshold that reduces FNR also increases FPR.

### Early Detection Cycles

```
For every window where the anomaly alarm fires:
    record the RUL at that moment (how many cycles remain)
Early detection = mean RUL across all true positive alerted windows
```

**Target: > 30 cycles**

This is the **headline business metric**. It answers: "How much warning does the system give before failure?" 30 cycles of warning gives a maintenance team enough time to schedule a repair slot, order parts, and plan the work. 5 cycles is nearly useless — the engine may fail before the repair can happen.

A common mistake is computing this only on windows with RUL < 30 (which measures "mean RUL of already-failing detected windows" — always around 14 regardless of model quality). The correct definition includes all alerted windows: an alarm at RUL=80 is 80 cycles of warning.

---

## Leakage Prevention

This is the most important design decision in the preprocessing pipeline.

**Wrong approach (row-based split):**
```
all rows → random 80/20 split → train / val
```
A sliding window from the "val" portion of engine #1 overlaps with a window from the "train" portion of engine #1. The model memorises the specific trajectory of that engine. Validation looks great; production fails on new engines.

**Correct approach (engine-ID split):**
```
all engine IDs → random 80/20 split → train engines / val engines
every cycle of engine #47 is either all-train or all-val, never both
```
The model is evaluated on engines it has never seen a single cycle from during training. This matches real production: you deploy on new machines, not machines you trained on.

**Scaler fit on healthy-train rows only:**

The MinMaxScaler is fitted exclusively on the healthy portion (RUL > 100) of the training engines. Fitting on all data, including degraded readings, stretches the scale toward the extremes of failure, compressing healthy readings into a narrower band and biasing the VAE's learned "normal".

---

## Quick Start

### Prerequisites

- Python >= 3.13
- `uv` package manager (or `pip`)
- NASA CMAPSS FD001 dataset (download from Kaggle or NASA)

### 1. Install dependencies

```bash
uv sync
# or: pip install -e .
```

### 2. Download the dataset

Place the raw files in `data/raw/CMaps/`:
```
data/raw/CMaps/
├── train_FD001.txt
├── test_FD001.txt
└── RUL_FD001.txt
```

### 3. Run preprocessing

```bash
python src/data/preprocess.py
```

Outputs saved to `data/processed/`:
- `train_sequences.npy` — healthy windows for training
- `val_sequences.npy` — all windows for validation
- `val_ruls.npy` — RUL labels for validation windows
- `test_sequences.npy` — last window per test engine
- `test_rul.npy` — ground-truth RUL for test engines
- `scaler.pkl` — fitted MinMaxScaler (required for inference)

### 4. Train

```bash
python src/models/trainer.py
```

Outputs saved to `models/`:
- `best_vae_lstm.pth` — best checkpoint (lowest val loss)
- `threshold.txt` — anomaly threshold at p95 of training scores
- `training_report.json` — all metrics in one JSON file

Track the run in MLflow:
```bash
mlflow ui
# open http://localhost:5000
```

### 5. Evaluate on unseen test engines

```bash
python src/models/evaluate.py
```

Outputs:
- `models/evaluation_plots/anomaly_score_vs_rul.png`
- `models/evaluation_plots/score_distribution.png`
- `models/evaluation_plots/rul_vs_score_by_zone.png`
- Updates `training_report.json` with a `test_evaluation` section

### 6. Run the API

```bash
python src/api/main.py
# or: uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

### 7. Run with Docker (API + Prometheus + Grafana)

```bash
cd docker
docker compose up --build
```

| Service | URL |
|---|---|
| API | http://localhost:8000 |
| API docs | http://localhost:8000/docs |
| Prometheus | http://localhost:9090 |
| Grafana | http://localhost:3000 (admin / assetsense) |

---

## API Reference

### `POST /predict`

Single-engine health prediction.

**Request:**
```json
{
  "engine_id": "engine_042",
  "sequence": [
    [0.52, 0.43, 0.61, "...14 values total"],
    "...30 rows total"
  ]
}
```

The API applies the production scaler internally — send raw sensor readings, not pre-scaled values.

**Response:**
```json
{
  "engine_id": "engine_042",
  "anomaly_score": 0.241,
  "health_status": "healthy",
  "raw_error": 0.000387,
  "threshold": 0.001607,
  "inference_ms": 3.2
}
```

**Health status mapping:**
- `healthy`: anomaly_score <= 0.3
- `warning`: 0.3 < anomaly_score <= 0.7
- `critical`: anomaly_score > 0.7

### `POST /predict/batch`

Multi-engine batch prediction. All engines are processed in a single GPU forward pass — approximately 10x faster than calling `/predict` in a loop because CUDA is highly parallel.

### `GET /health`

Liveness and model quality check. Returns the key metrics from `training_report.json`.

### `GET /model/info`

Returns the complete `training_report.json` — all training, validation, and test metrics.

### `GET /metrics`

Prometheus scrape endpoint. Exposes:
- `assetsense_requests_total` — request count by endpoint
- `assetsense_prediction_latency_seconds` — latency histogram by endpoint
- `assetsense_anomaly_score_observed` — distribution of normalised scores across all predictions
- `assetsense_critical_alerts_total` — cumulative critical predictions

---

## Monitoring Stack

Prometheus scrapes `/metrics` every 15 seconds. Grafana reads from Prometheus and lets you build dashboards for:

- **Fleet health over time** — is the mean anomaly score across all engines rising? A rising fleet-wide score suggests a systemic issue rather than a single engine failure.
- **Alert rate** — how many critical predictions per hour? Sudden spikes need investigation.
- **Inference latency** — p50/p95/p99 latency per endpoint.
- **Score distribution shift** — if the histogram of scores drifts toward higher buckets over weeks, it may indicate real fleet degradation or that the model needs retraining on newer data.

---

## Using This Repo as a Benchmark

If you are building your own anomaly detection system for time-series sensor data and want to use AssetSense as a comparison baseline, here is what to replicate.

### Preprocessing to replicate

1. Drop the 7 constant sensors (s1, s5, s6, s10, s16, s18, s19)
2. Cap RUL at 125
3. Split by engine ID (not by row) — 80 train / 20 val, `random_state=42`
4. Fit MinMaxScaler on healthy training rows only (RUL > 100)
5. Sliding window of length 30, step 1
6. Train only on windows whose last cycle has RUL > 100

### Target metrics to beat on the 100 test engines

| Metric | Target |
|---|---|
| AUC-ROC | > 0.85 |
| Separation ratio | > 2.0 |
| Score-RUL correlation | > 0.5 |
| Generalisation gap | < 0.05 |
| False positive rate | < 5% |
| False negative rate | < 5% |
| Early detection cycles | > 30 |

Run `python src/models/evaluate.py` after training to get the numbers for this repo on your machine.

### Common failure modes to avoid

| Problem | Symptom | Fix |
|---|---|---|
| KL collapse | `kl_loss` goes to 0, all scores are nearly identical | Add KL annealing; check encoder linear heads are connected |
| Window overlap leakage | Val AUC is high but test AUC drops significantly | Use engine-ID split, not row split |
| Scaler leakage | Healthy and degraded score distributions overlap unexpectedly | Fit scaler only on healthy train rows; never refit on val/test |
| Alert fatigue | FPR > 5% | Increase threshold percentile from p95 toward p97–p99 |
| Late detection | Early detection cycles < 10 | Increase `healthy_rul_threshold` so the model learns a stricter "normal" |

---

## Dependencies

| Package | Role |
|---|---|
| `torch` | VAE-LSTM model, training loop, inference |
| `numpy` | Array operations, sliding windows, metrics |
| `pandas` | Loading and manipulating the raw CMAPSS dataset |
| `scikit-learn` | MinMaxScaler, AUC-ROC, train/test split |
| `mlflow` | Experiment tracking — logs every metric with its epoch number |
| `fastapi` + `uvicorn` | HTTP inference service |
| `pydantic` | Request/response schema validation |
| `prometheus-client` | Metrics exposition for the monitoring stack |
| `joblib` | Serialising and loading the fitted scaler |
| `pyyaml` | Reading `configs/config.yaml` |
| `scipy` | Pearson correlation for the score-RUL test |
| `matplotlib` | Evaluation plots |
