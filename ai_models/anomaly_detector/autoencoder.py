"""
autoencoder.py
==============
PyTorch AutoEncoder for Anomaly Detection in the Intelligent Real-Time
Anomaly Detection platform.

Architecture
------------
Encoder:  input_dim → 64 → 32 → 16  (latent representation)
Decoder:  16 → 32 → 64 → input_dim  (reconstruction)

Anomaly detection principle:
  The model is trained on **normal** data. At inference time, anomalous samples
  produce high reconstruction error (MSE) because the latent space has never
  seen such patterns. A configurable threshold converts the continuous error
  into a binary anomaly label.

Key features:
  - Configurable hidden layer sizes and latent dimension
  - BatchNorm + Dropout for regularisation
  - ELU activation (smoother gradient than ReLU, better for reconstruction)
  - Training method with early stopping and LR scheduler
  - Supports CPU and CUDA (MPS on Apple Silicon auto-detected)
  - ``reconstruction_error(x)`` → per-sample MSE
  - ``anomaly_score(x, threshold)`` → binary labels
  - ``fit(dataloader, epochs, lr)`` → training loop

Usage::

    import torch
    from autoencoder import AnomalyAutoEncoder

    model = AnomalyAutoEncoder(input_dim=40)
    model.fit(train_loader, epochs=50, lr=1e-3)

    scores = model.reconstruction_error(X_tensor)          # shape (N,)
    labels = model.anomaly_score(X_tensor, threshold=0.05) # shape (N,)
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Helper: Encoder Block
# ---------------------------------------------------------------------------


def _make_encoder_block(
    in_features: int,
    out_features: int,
    dropout_rate: float,
    use_batch_norm: bool,
) -> nn.Sequential:
    """
    Build a single encoder block: Linear → [BatchNorm] → ELU → [Dropout].

    Parameters
    ----------
    in_features : int
        Input feature dimension.
    out_features : int
        Output feature dimension.
    dropout_rate : float
        Dropout probability (0 = disabled).
    use_batch_norm : bool
        Whether to include batch normalisation.

    Returns
    -------
    nn.Sequential
        Encoder block as a sequential module.
    """
    layers: list[nn.Module] = [nn.Linear(in_features, out_features)]
    if use_batch_norm:
        layers.append(nn.BatchNorm1d(out_features))
    layers.append(nn.ELU(inplace=True))
    if dropout_rate > 0.0:
        layers.append(nn.Dropout(p=dropout_rate))
    return nn.Sequential(*layers)


def _make_decoder_block(
    in_features: int,
    out_features: int,
    dropout_rate: float,
    use_batch_norm: bool,
    activation: nn.Module | None = None,
) -> nn.Sequential:
    """
    Build a single decoder block: Linear → [BatchNorm] → ELU|activation → [Dropout].

    Parameters
    ----------
    in_features : int
        Input feature dimension.
    out_features : int
        Output feature dimension.
    dropout_rate : float
        Dropout probability.
    use_batch_norm : bool
        Whether to include batch normalisation.
    activation : nn.Module | None
        Custom activation for the last layer (e.g. Sigmoid). If None, ELU is used.

    Returns
    -------
    nn.Sequential
        Decoder block as a sequential module.
    """
    layers: list[nn.Module] = [nn.Linear(in_features, out_features)]
    if use_batch_norm and activation is None:
        layers.append(nn.BatchNorm1d(out_features))
    act = activation if activation is not None else nn.ELU(inplace=True)
    layers.append(act)
    if dropout_rate > 0.0 and activation is None:
        layers.append(nn.Dropout(p=dropout_rate))
    return nn.Sequential(*layers)


# ---------------------------------------------------------------------------
# Main AutoEncoder Module
# ---------------------------------------------------------------------------


class AnomalyAutoEncoder(nn.Module):
    """
    Symmetric AutoEncoder for unsupervised anomaly detection.

    The encoder compresses the input into a low-dimensional latent space;
    the decoder reconstructs the original input. High reconstruction error
    at inference time indicates a potential anomaly.

    Architecture (default hidden_dims = [64, 32])::

        Encoder:  input_dim  →  64  →  32  →  latent_dim (16)
        Decoder:  latent_dim →  32  →  64  →  input_dim

    Parameters
    ----------
    input_dim : int
        Dimensionality of the input feature vector.
    latent_dim : int
        Dimensionality of the bottleneck latent space.
    hidden_dims : list[int]
        Hidden layer sizes for the encoder (reversed for decoder).
    dropout_rate : float
        Dropout probability applied after each activation (set 0 to disable).
    use_batch_norm : bool
        Whether to apply batch normalisation in each block.
    device : str | None
        Target device (``"cpu"``, ``"cuda"``, ``"mps"``).
        If None, auto-selects the best available device.
    """

    def __init__(
        self,
        input_dim: int,
        latent_dim: int = 16,
        hidden_dims: list[int] | None = None,
        dropout_rate: float = 0.1,
        use_batch_norm: bool = True,
        device: str | None = None,
    ) -> None:
        super().__init__()

        self.input_dim      = input_dim
        self.latent_dim     = latent_dim
        self.hidden_dims    = hidden_dims or [64, 32]
        self.dropout_rate   = dropout_rate
        self.use_batch_norm = use_batch_norm

        # Device selection
        if device is None:
            if torch.cuda.is_available():
                self._device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                self._device = torch.device("mps")
            else:
                self._device = torch.device("cpu")
        else:
            self._device = torch.device(device)

        # ---- Build Encoder ----
        enc_layers: list[nn.Module] = []
        in_dim = input_dim
        for out_dim in self.hidden_dims:
            enc_layers.append(
                _make_encoder_block(in_dim, out_dim, dropout_rate, use_batch_norm)
            )
            in_dim = out_dim
        # Latent projection (no activation, raw linear for maximum flexibility)
        enc_layers.append(nn.Linear(in_dim, latent_dim))
        self.encoder: nn.Sequential = nn.Sequential(*enc_layers)

        # ---- Build Decoder ----
        dec_layers: list[nn.Module] = []
        in_dim = latent_dim
        for out_dim in reversed(self.hidden_dims):
            dec_layers.append(
                _make_decoder_block(in_dim, out_dim, dropout_rate, use_batch_norm)
            )
            in_dim = out_dim
        # Output layer — no activation (features are z-scored; can be negative)
        dec_layers.append(nn.Linear(in_dim, input_dim))
        self.decoder: nn.Sequential = nn.Sequential(*dec_layers)

        # Training state
        self.threshold_: float | None = None   # set during fit() or externally
        self.training_history_: list[dict] = []

        self.to(self._device)
        logger.info("AnomalyAutoEncoder initialised on %s | input=%d, latent=%d",
                    self._device, input_dim, latent_dim)

    # -----------------------------------------------------------------------
    # Forward pass
    # -----------------------------------------------------------------------

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode then decode the input tensor.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape ``(batch_size, input_dim)``.

        Returns
        -------
        torch.Tensor
            Reconstructed tensor of shape ``(batch_size, input_dim)``.
        """
        latent = self.encoder(x)
        return self.decoder(latent)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Return the latent representation of the input.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor ``(batch_size, input_dim)``.

        Returns
        -------
        torch.Tensor
            Latent tensor ``(batch_size, latent_dim)``.
        """
        return self.encoder(x)

    # -----------------------------------------------------------------------
    # Anomaly scoring
    # -----------------------------------------------------------------------

    @torch.no_grad()
    def reconstruction_error(self, x: torch.Tensor) -> torch.Tensor:
        """
        Compute per-sample reconstruction MSE.

        The model is placed in evaluation mode automatically during this call.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor ``(N, input_dim)``.

        Returns
        -------
        torch.Tensor
            1-D tensor of shape ``(N,)`` containing per-sample MSE values.
        """
        self.eval()
        x = x.to(self._device)
        x_hat = self.forward(x)
        # Mean over feature dimension → scalar per sample
        errors = torch.mean((x - x_hat) ** 2, dim=1)
        return errors.cpu()

    @torch.no_grad()
    def anomaly_score(
        self,
        x: torch.Tensor,
        threshold: float | None = None,
    ) -> torch.Tensor:
        """
        Return binary anomaly labels (1 = anomaly, 0 = normal).

        Parameters
        ----------
        x : torch.Tensor
            Input tensor ``(N, input_dim)``.
        threshold : float | None
            Reconstruction error threshold. If None, uses ``self.threshold_``
            (set during :meth:`fit`).

        Returns
        -------
        torch.Tensor
            Binary int tensor of shape ``(N,)``.

        Raises
        ------
        ValueError
            If no threshold has been provided or previously fitted.
        """
        thr = threshold if threshold is not None else self.threshold_
        if thr is None:
            raise ValueError(
                "No threshold provided. Pass `threshold` argument or call `fit()` first."
            )
        errors = self.reconstruction_error(x)
        return (errors > thr).int()

    # -----------------------------------------------------------------------
    # Training
    # -----------------------------------------------------------------------

    def fit(
        self,
        dataloader: DataLoader,
        epochs: int = 50,
        lr: float = 1e-3,
        weight_decay: float = 1e-5,
        patience: int = 10,
        min_delta: float = 1e-6,
        threshold_percentile: float = 95.0,
        validation_loader: DataLoader | None = None,
        verbose: bool = True,
    ) -> "AnomalyAutoEncoder":
        """
        Train the AutoEncoder on (assumed) normal data.

        The anomaly threshold is automatically set to the ``threshold_percentile``
        percentile of the training reconstruction errors after training completes.

        Parameters
        ----------
        dataloader : DataLoader
            DataLoader yielding batches of normal samples (tensors or
            (tensor, tensor) tuples).
        epochs : int
            Maximum number of training epochs.
        lr : float
            Initial Adam learning rate.
        weight_decay : float
            L2 regularisation strength.
        patience : int
            Early stopping patience (epochs without improvement).
        min_delta : float
            Minimum improvement in validation loss to reset patience counter.
        threshold_percentile : float
            Percentile of training reconstruction errors used to set the
            anomaly detection threshold (default 95th percentile).
        validation_loader : DataLoader | None
            Optional validation DataLoader. If provided, early stopping is
            based on validation loss; otherwise uses training loss.
        verbose : bool
            Whether to print per-epoch progress.

        Returns
        -------
        AnomalyAutoEncoder
            Self (for method chaining).
        """
        self.to(self._device)
        criterion = nn.MSELoss()
        optimizer = optim.Adam(self.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=patience // 2
        )

        best_loss    = float("inf")
        patience_cnt = 0
        self.training_history_ = []

        for epoch in range(1, epochs + 1):
            # ---- Training step ----
            self.train()
            train_losses: list[float] = []
            for batch in dataloader:
                x_batch = batch[0] if isinstance(batch, (list, tuple)) else batch
                x_batch = x_batch.to(self._device).float()

                optimizer.zero_grad()
                x_hat = self.forward(x_batch)
                loss  = criterion(x_hat, x_batch)
                loss.backward()
                nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
                optimizer.step()
                train_losses.append(loss.item())

            mean_train_loss = float(np.mean(train_losses))

            # ---- Validation step ----
            val_loss: float | None = None
            if validation_loader is not None:
                val_loss = self._eval_loss(validation_loader, criterion)
                monitor_loss = val_loss
            else:
                monitor_loss = mean_train_loss

            scheduler.step(monitor_loss)

            # ---- Early stopping ----
            if monitor_loss < best_loss - min_delta:
                best_loss    = monitor_loss
                patience_cnt = 0
                # Save best weights in memory
                self._best_state = {k: v.clone() for k, v in self.state_dict().items()}
            else:
                patience_cnt += 1

            record: dict = {
                "epoch":      epoch,
                "train_loss": mean_train_loss,
                "val_loss":   val_loss,
                "lr":         optimizer.param_groups[0]["lr"],
            }
            self.training_history_.append(record)

            if verbose and (epoch % max(1, epochs // 10) == 0 or epoch == 1):
                val_str = f" | val_loss={val_loss:.6f}" if val_loss is not None else ""
                logger.info("Epoch %3d/%d | train_loss=%.6f%s | lr=%.2e",
                            epoch, epochs, mean_train_loss, val_str,
                            optimizer.param_groups[0]["lr"])

            if patience_cnt >= patience:
                logger.info("Early stopping triggered at epoch %d.", epoch)
                break

        # Restore best weights
        if hasattr(self, "_best_state"):
            self.load_state_dict(self._best_state)

        # Set anomaly threshold from training data reconstruction errors
        self.threshold_ = self._compute_threshold(dataloader, threshold_percentile)
        logger.info("Anomaly threshold set to %.6f (%.0f-th pct of train errors).",
                    self.threshold_, threshold_percentile)
        return self

    # -----------------------------------------------------------------------
    # Persistence
    # -----------------------------------------------------------------------

    def save(self, path: str | Path) -> None:
        """
        Save model weights and configuration to disk.

        Parameters
        ----------
        path : str | Path
            File path for the saved ``.pt`` checkpoint.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "state_dict":   self.state_dict(),
                "config": {
                    "input_dim":      self.input_dim,
                    "latent_dim":     self.latent_dim,
                    "hidden_dims":    self.hidden_dims,
                    "dropout_rate":   self.dropout_rate,
                    "use_batch_norm": self.use_batch_norm,
                },
                "threshold":         self.threshold_,
                "training_history":  self.training_history_,
            },
            path,
        )
        logger.info("Model saved to %s", path)

    @classmethod
    def load(cls, path: str | Path, device: str | None = None) -> "AnomalyAutoEncoder":
        """
        Load a saved model checkpoint.

        Parameters
        ----------
        path : str | Path
            File path of the saved ``.pt`` checkpoint.
        device : str | None
            Override device for the loaded model.

        Returns
        -------
        AnomalyAutoEncoder
            Loaded model in evaluation mode.
        """
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        cfg  = ckpt["config"]
        model = cls(device=device, **cfg)
        model.load_state_dict(ckpt["state_dict"])
        model.threshold_         = ckpt.get("threshold")
        model.training_history_  = ckpt.get("training_history", [])
        model.eval()
        logger.info("Model loaded from %s (threshold=%.6f)", path, model.threshold_ or -1.0)
        return model

    # -----------------------------------------------------------------------
    # Private helpers
    # -----------------------------------------------------------------------

    @torch.no_grad()
    def _eval_loss(self, loader: DataLoader, criterion: nn.Module) -> float:
        """Evaluate average loss on a DataLoader without gradient tracking."""
        self.eval()
        losses: list[float] = []
        for batch in loader:
            x_batch = batch[0] if isinstance(batch, (list, tuple)) else batch
            x_batch = x_batch.to(self._device).float()
            x_hat   = self.forward(x_batch)
            loss    = criterion(x_hat, x_batch)
            losses.append(loss.item())
        return float(np.mean(losses))

    @torch.no_grad()
    def _compute_threshold(self, loader: DataLoader, percentile: float) -> float:
        """
        Compute the reconstruction error threshold from a DataLoader.

        Parameters
        ----------
        loader : DataLoader
            DataLoader yielding (normal) samples.
        percentile : float
            Percentile (0–100) of reconstruction errors to use as threshold.

        Returns
        -------
        float
            Threshold value.
        """
        self.eval()
        all_errors: list[float] = []
        for batch in loader:
            x_batch = batch[0] if isinstance(batch, (list, tuple)) else batch
            x_batch = x_batch.to(self._device).float()
            x_hat   = self.forward(x_batch)
            errs    = torch.mean((x_batch - x_hat) ** 2, dim=1)
            all_errors.extend(errs.cpu().tolist())
        return float(np.percentile(all_errors, percentile))

    def __repr__(self) -> str:
        return (
            f"AnomalyAutoEncoder("
            f"input_dim={self.input_dim}, "
            f"latent_dim={self.latent_dim}, "
            f"hidden_dims={self.hidden_dims}, "
            f"device={self._device}, "
            f"threshold={self.threshold_})"
        )


# ---------------------------------------------------------------------------
# Convenience: build DataLoader from numpy array
# ---------------------------------------------------------------------------


def make_dataloader(
    X: np.ndarray,
    batch_size: int = 256,
    shuffle: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    """
    Wrap a NumPy array in a PyTorch DataLoader.

    Parameters
    ----------
    X : np.ndarray
        Feature matrix of shape ``(N, D)``.
    batch_size : int
        Mini-batch size.
    shuffle : bool
        Whether to shuffle samples each epoch.
    num_workers : int
        Number of worker processes for data loading.

    Returns
    -------
    DataLoader
        Configured DataLoader yielding ``(x_batch,)`` tuples.
    """
    tensor = torch.tensor(X, dtype=torch.float32)
    dataset = TensorDataset(tensor)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=torch.cuda.is_available(),
    )


# ---------------------------------------------------------------------------
# CLI smoke-test
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s | %(message)s")

    rng      = np.random.default_rng(0)
    X_normal = rng.normal(0, 1, (2000, 40)).astype(np.float32)
    X_test   = np.vstack([
        rng.normal(0, 1, (100, 40)),   # normal
        rng.normal(5, 2, (20,  40)),   # anomalies (shifted distribution)
    ]).astype(np.float32)

    loader_train = make_dataloader(X_normal, batch_size=128, shuffle=True)
    loader_test  = make_dataloader(X_test,   batch_size=128, shuffle=False)

    model = AnomalyAutoEncoder(input_dim=40, latent_dim=8, hidden_dims=[64, 32])
    model.fit(loader_train, epochs=20, lr=1e-3, patience=5, verbose=True)

    X_tensor = torch.tensor(X_test)
    errors   = model.reconstruction_error(X_tensor)
    labels   = model.anomaly_score(X_tensor)

    print(f"\nMean error (normal): {errors[:100].mean():.4f}")
    print(f"Mean error (anomaly): {errors[100:].mean():.4f}")
    print(f"Anomaly detections:  {labels[100:].sum().item()} / 20")
    print("\nSmoke-test PASSED ✓")
