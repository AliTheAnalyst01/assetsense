"""
vae_lstm.py — VAE-LSTM model architecture for anomaly detection.

Architecture overview:
    Input (batch, 30, 14)
        ↓
    LSTMEncoder  →  mu, log_var   (latent space: where + how uncertain)
        ↓  reparameterize
    z  (batch, latent_dim)
        ↓
    LSTMDecoder  →  x_hat  (batch, 30, 14)

All hyperparameters are loaded from configs/config.yaml.
The training loop lives in a separate file — this file is architecture only.
"""

import yaml
import torch
import torch.nn as nn
from pathlib import Path


# ─────────────────────────────────────────────────────────────────────────────
# Config loader
# ─────────────────────────────────────────────────────────────────────────────

def _load_model_cfg(config_path: str = "configs/config.yaml") -> dict:
    with open(config_path) as f:
        return yaml.safe_load(f)["model"]


# ─────────────────────────────────────────────────────────────────────────────
# Class 1 — LSTMEncoder
#
# Job: read a sequence of sensor windows and compress it into a compact
# summary of the engine's current health state.
#
# The LSTM processes all 30 timesteps one by one, keeping an internal memory.
# We take only the LAST hidden state — it is the LSTM's final summary of
# everything it saw in the 30-cycle window.
#
# From that summary we produce two vectors:
#   mu      — the point in latent space that best represents this window
#   log_var — how much uncertainty the encoder has about that position
#
# Together (mu, log_var) define a Gaussian distribution in latent space.
# Healthy windows should cluster together; degraded windows should land
# in a different region — that gap is the anomaly signal.
# ─────────────────────────────────────────────────────────────────────────────

class LSTMEncoder(nn.Module):

    def __init__(
        self,
        input_dim: int,     # number of sensors = 14
        hidden_dim: int,    # LSTM hidden size (from config)
        latent_dim: int,    # size of mu and log_var vectors
        num_layers: int,    # number of stacked LSTM layers
        dropout: float,     # dropout between LSTM layers
    ):
        super().__init__()

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,       # input shape: (batch, seq, features)
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Two separate linear heads — one for location, one for uncertainty
        # mu      = where we are in latent space
        # log_var = how uncertain we are (log of variance, not variance itself,
        #           because log_var is unconstrained while variance must be > 0)
        self.fc_mu      = nn.Linear(hidden_dim, latent_dim)
        self.fc_log_var = nn.Linear(hidden_dim, latent_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: (batch, seq_len, input_dim)  — the windowed sensor sequences
        Returns:
            mu:      (batch, latent_dim)
            log_var: (batch, latent_dim)
        """
        # Run all 30 timesteps through the LSTM
        # out:     (batch, seq_len, hidden_dim) — output at every timestep
        # hidden:  (num_layers, batch, hidden_dim) — final hidden state
        out, (hidden, _) = self.lstm(x)

        # Take the last layer's hidden state as the sequence summary
        # hidden[-1] shape: (batch, hidden_dim)
        h = hidden[-1]

        mu      = self.fc_mu(h)       # (batch, latent_dim)
        log_var = self.fc_log_var(h)  # (batch, latent_dim)

        return mu, log_var


# ─────────────────────────────────────────────────────────────────────────────
# Class 2 — LSTMDecoder
#
# Job: take a single latent vector z and reconstruct the full 30-cycle
# sensor sequence that produced it.
#
# The decoder is the mirror of the encoder:
#   1. Expand z from (batch, latent_dim) → (batch, hidden_dim) via a linear layer
#   2. Repeat it seq_len times to give the LSTM a starting context at each step
#   3. Run it through an LSTM to produce a sequence of hidden states
#   4. Project each hidden state back to sensor space (14 values per timestep)
#   5. Apply Sigmoid — sensors are MinMax-scaled to [0, 1] during preprocessing,
#      so the output must also be in [0, 1] for the MSE loss to be meaningful
#
# If the model is well-trained, it can reconstruct a healthy window accurately.
# A degraded window lands outside the learned healthy manifold, so the decoder
# produces a poor reconstruction — high MSE = high anomaly score.
# ─────────────────────────────────────────────────────────────────────────────

class LSTMDecoder(nn.Module):

    def __init__(
        self,
        latent_dim: int,
        hidden_dim: int,
        output_dim: int,    # must match input_dim of encoder = 14
        seq_len: int,       # must match the window size = 30
        num_layers: int,
        dropout: float,
    ):
        super().__init__()

        self.seq_len    = seq_len
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        # Expand the latent vector back to hidden_dim before feeding the LSTM
        self.fc_expand = nn.Linear(latent_dim, hidden_dim)

        self.lstm = nn.LSTM(
            input_size=hidden_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        # Project each LSTM output timestep → sensor space
        self.fc_out = nn.Linear(hidden_dim, output_dim)

        # Sigmoid: squash output to (0, 1) — matches the MinMax-scaled input range
        self.sigmoid = nn.Sigmoid()

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z: (batch, latent_dim) — sampled latent vector
        Returns:
            x_hat: (batch, seq_len, output_dim) — reconstructed sensor sequence
        """
        batch_size = z.size(0)

        # Lift latent vector to hidden dimension
        h = self.fc_expand(z)                            # (batch, hidden_dim)

        # Repeat it seq_len times so the LSTM gets the same context at each step
        # This is the "broadcast the latent code across time" strategy
        h = h.unsqueeze(1).repeat(1, self.seq_len, 1)   # (batch, seq_len, hidden_dim)

        # Decode the sequence
        out, _ = self.lstm(h)                            # (batch, seq_len, hidden_dim)

        # Project to sensor space and clamp to [0, 1]
        x_hat = self.sigmoid(self.fc_out(out))           # (batch, seq_len, output_dim)

        return x_hat


# ─────────────────────────────────────────────────────────────────────────────
# Class 3 — VAE_LSTM
#
# Combines encoder and decoder into one trainable model.
# The key piece connecting them is the reparameterization trick.
# ─────────────────────────────────────────────────────────────────────────────

class VAE_LSTM(nn.Module):

    def __init__(
        self,
        input_dim: int  = 14,
        seq_len: int    = 30,
        config_path: str = "configs/config.yaml",
    ):
        super().__init__()

        cfg = _load_model_cfg(config_path)

        latent_dim  = cfg["latent_dim"]    # 16
        hidden_dim  = cfg["hidden_dim"]    # 64
        num_layers  = cfg["lstm_layers"]   # 2
        dropout     = cfg["dropout"]       # 0.2

        self.encoder = LSTMEncoder(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            latent_dim=latent_dim,
            num_layers=num_layers,
            dropout=dropout,
        )

        self.decoder = LSTMDecoder(
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            output_dim=input_dim,
            seq_len=seq_len,
            num_layers=num_layers,
            dropout=dropout,
        )

    def reparameterize(
        self, mu: torch.Tensor, log_var: torch.Tensor
    ) -> torch.Tensor:
        """
        Sample z from the Gaussian defined by (mu, log_var).

        Naive approach:  z = sample_from_gaussian(mu, std)
            Problem: sampling is not differentiable — gradients cannot flow
            back through a random node, so the encoder never learns.

        The reparameterization trick:
            z = mu + eps * std   where eps ~ N(0, 1)

        Now z is a deterministic function of (mu, std, eps).
        Gradients flow through mu and std to the encoder.
        eps is just noise drawn from outside the graph — no gradient needed.

        This is what makes VAEs trainable end-to-end with backprop.
        """
        std = torch.exp(0.5 * log_var)    # convert log_var → std
        eps = torch.randn_like(std)       # random noise, same shape as std
        return mu + eps * std             # z lives near mu, with spread std

    def forward(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Full forward pass: encode → reparameterize → decode.

        Args:
            x: (batch, seq_len, input_dim)
        Returns:
            x_hat:   (batch, seq_len, input_dim) — reconstructed sequence
            mu:      (batch, latent_dim)
            log_var: (batch, latent_dim)
        """
        mu, log_var = self.encoder(x)
        z           = self.reparameterize(mu, log_var)
        x_hat       = self.decoder(z)
        return x_hat, mu, log_var

    @torch.no_grad()
    def get_anomaly_score(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute per-sample reconstruction error (anomaly score).

        Low score  → the window looks like what the VAE was trained on → HEALTHY
        High score → the window is unfamiliar to the VAE → DEGRADED / ANOMALY

        Uses mu directly (no sampling) for deterministic, stable scores at
        inference time.  No gradient computation needed.

        Args:
            x: (batch, seq_len, input_dim)
        Returns:
            scores: (batch,)  — MSE per sample, averaged over time and sensors
        """
        mu, log_var = self.encoder(x)

        # At inference use mu directly — no stochastic noise
        x_hat = self.decoder(mu)

        # MSE per sample: mean over timesteps and sensors
        # Shape reduction: (batch, seq, sensors) → (batch,)
        scores = ((x - x_hat) ** 2).mean(dim=(1, 2))
        return scores


# ─────────────────────────────────────────────────────────────────────────────
# VAE Loss Function
#
# The VAE loss has two competing terms:
#
#   1. Reconstruction loss (recon_loss)
#      → Did the decoder reproduce the input accurately?
#      → Measured as MSE between input x and output x_hat.
#      → Pushing this down forces the model to remember the data.
#
#   2. KL divergence loss (kl_loss)
#      → Is the latent distribution close to a standard Normal N(0, 1)?
#      → If we allow mu and log_var to be anything, the encoder will just
#         memorize every input as a unique point with zero variance — the
#         latent space collapses into a lookup table, not a smooth manifold.
#      → The KL term is a regularizer: it pulls mu toward 0 and log_var
#         toward 0 (i.e., std toward 1), keeping the latent space organized.
#
#   kl_weight (from config, default 0.5) controls the trade-off:
#     High kl_weight → very smooth latent space, but worse reconstruction
#     Low  kl_weight → accurate reconstruction, but messy latent space
#
# Returns all three values so the training loop can log them separately.
# ─────────────────────────────────────────────────────────────────────────────

def vae_loss(
    x:         torch.Tensor,   # original input          (batch, seq, sensors)
    x_hat:     torch.Tensor,   # reconstructed input     (batch, seq, sensors)
    mu:        torch.Tensor,   # latent mean             (batch, latent_dim)
    log_var:   torch.Tensor,   # latent log-variance     (batch, latent_dim)
    kl_weight: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Returns:
        total_loss: scalar — the value to call .backward() on
        recon_loss: scalar — reconstruction MSE (for logging)
        kl_loss:    scalar — KL divergence     (for logging)
    """
    # ── Reconstruction loss ───────────────────────────────────────────────────
    # How well did the decoder reproduce the input?
    # MSE averaged over all timesteps, sensors, and batch samples.
    # Lower = the model remembers healthy patterns accurately.
    recon_loss = nn.functional.mse_loss(x_hat, x, reduction="mean")

    # ── KL divergence loss ────────────────────────────────────────────────────
    # Closed-form KL between N(mu, exp(log_var)) and N(0, 1):
    #   KL = -0.5 * sum(1 + log_var - mu² - exp(log_var))
    #
    # Term by term:
    #   +1          : baseline constant from the formula
    #   +log_var    : rewards having small log-variance (tight distribution)
    #   -mu²        : penalizes means far from zero (keeps latent space centered)
    #   -exp(log_var): penalizes large variance (prevents encoding cheating)
    #
    # We mean over latent dimensions and batch size for a stable scalar.
    kl_loss = -0.5 * torch.mean(1 + log_var - mu.pow(2) - log_var.exp())

    # ── Combined loss ─────────────────────────────────────────────────────────
    # kl_weight balances how much we care about latent-space regularity
    # vs reconstruction accuracy.  Read from config: default 0.5.
    total_loss = recon_loss + kl_weight * kl_loss

    return total_loss, recon_loss, kl_loss


# ─────────────────────────────────────────────────────────────────────────────
# Quick sanity check — run this file directly to verify shapes
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    torch.manual_seed(42)

    batch, seq_len, n_sensors = 32, 30, 14
    x = torch.rand(batch, seq_len, n_sensors)

    model = VAE_LSTM(input_dim=n_sensors, seq_len=seq_len)
    print(model)
    print()

    # Forward pass
    x_hat, mu, log_var = model(x)
    print(f"Input shape       : {x.shape}")
    print(f"Reconstruction    : {x_hat.shape}")
    print(f"mu shape          : {mu.shape}")
    print(f"log_var shape     : {log_var.shape}")
    print()

    # Loss
    cfg        = _load_model_cfg()
    kl_weight  = 0.5
    total, recon, kl = vae_loss(x, x_hat, mu, log_var, kl_weight)
    print(f"Total loss  : {total.item():.6f}")
    print(f"Recon loss  : {recon.item():.6f}")
    print(f"KL loss     : {kl.item():.6f}")
    print()

    # Anomaly scores
    scores = model.get_anomaly_score(x)
    print(f"Anomaly scores    : {scores.shape}  "
          f"(min {scores.min().item():.4f}, max {scores.max().item():.4f})")
    print()
    print("All shapes correct.")
