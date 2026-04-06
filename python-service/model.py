import logging
from typing import List, Optional, Dict, Any
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)

# Model Architectures from the enhanced script

class DenseAutoencoder(nn.Module):
    def __init__(self, input_dim: int = 50, latent_dim: int = 8):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.1),
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.1),
            nn.Linear(32, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.BatchNorm1d(32),
            nn.LeakyReLU(0.1),
            nn.Linear(32, 64),
            nn.BatchNorm1d(64),
            nn.LeakyReLU(0.1),
            nn.Linear(64, input_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        x_hat = self.decoder(z)
        return x_hat

class LSTMAutoencoder(nn.Module):
    def __init__(self, seq_len: int = 50, hidden_dim: int = 32, latent_dim: int = 8, num_layers: int = 1):
        super().__init__()
        self.seq_len = seq_len
        self.latent_dim = latent_dim
        self.hidden_dim = hidden_dim

        self.encoder_lstm = nn.LSTM(
            input_size=1,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.enc_fc = nn.Linear(hidden_dim, latent_dim)

        self.dec_fc = nn.Linear(latent_dim, hidden_dim)

        self.decoder_lstm = nn.LSTM(
            input_size=latent_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
        )
        self.output_fc = nn.Linear(hidden_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.unsqueeze(-1)
        _, (h_n, _) = self.encoder_lstm(x)
        z = self.enc_fc(h_n[-1])
        z_rep = z.unsqueeze(1).repeat(1, self.seq_len, 1)
        h0 = self.dec_fc(z).unsqueeze(0)
        c0 = torch.zeros_like(h0)
        out, _ = self.decoder_lstm(z_rep, (h0, c0))
        x_hat = self.output_fc(out).squeeze(-1)
        return x_hat

# Utility functions

def sliding_windows(signal: np.ndarray, window_size: int = 50, stride: int = 1) -> np.ndarray:
    windows = np.lib.stride_tricks.sliding_window_view(signal, window_shape=window_size)
    return windows[::stride]

def window_labels(labels: np.ndarray, window_size: int = 50, stride: int = 1) -> np.ndarray:
    raw = np.lib.stride_tricks.sliding_window_view(labels, window_shape=window_size)
    return raw[::stride].max(axis=1)

def train_autoencoder(model: nn.Module, X_train: np.ndarray, epochs: int = 60, batch_size: int = 128, lr: float = 1e-3, device: str = "cpu") -> list[float]:
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.MSELoss()

    X_tensor = torch.tensor(X_train, dtype=torch.float32)
    loader = DataLoader(TensorDataset(X_tensor), batch_size=batch_size, shuffle=True)

    loss_history = []
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for (batch,) in loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            recon = model(batch)
            loss = criterion(recon, batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            epoch_loss += loss.item() * len(batch)
        scheduler.step()
        avg = epoch_loss / len(X_train)
        loss_history.append(avg)
    return loss_history

@torch.no_grad()
def reconstruction_errors(model: nn.Module, X: np.ndarray, device: str = "cpu") -> np.ndarray:
    model.eval()
    X_tensor = torch.tensor(X, dtype=torch.float32).to(device)
    recon = model(X_tensor)
    errors = ((X_tensor - recon) ** 2).mean(dim=1).cpu().numpy()
    return errors

def calibrate_threshold(val_errors: np.ndarray, k: float = 3.0) -> float:
    mu = val_errors.mean()
    sigma = val_errors.std()
    threshold = mu + k * sigma
    return float(threshold)

# Data preparation

def _prepare_dataframe(data: pd.DataFrame, target_column: str, mode: str) -> tuple[pd.DataFrame, np.ndarray]:
    df = data.copy()
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
        df = df.sort_values('Date')
        df = df.set_index('Date')

    numeric_df = df.select_dtypes(include=[np.number]).copy()
    if numeric_df.empty:
        raise ValueError('Input must contain at least one numeric feature.')

    if mode == 'univariate':
        if not target_column:
            target_column = numeric_df.columns[0]
        if target_column not in numeric_df.columns:
            raise ValueError(f'Target column {target_column} is not numeric or does not exist.')
        signal = numeric_df[target_column].values.astype(np.float32)
    else:
        # For multivariate, flatten or something, but for now, assume univariate
        if target_column and target_column in numeric_df.columns:
            signal = numeric_df[target_column].values.astype(np.float32)
        else:
            signal = numeric_df.iloc[:, 0].values.astype(np.float32)  # first column

    return df, signal

def _series_to_records(index, values, errors, is_anomalies, columns):
    records = []
    for i, (val, err, is_anom) in enumerate(zip(values, errors, is_anomalies)):
        record = {columns[0]: float(val), 'error': float(err), 'is_anomaly': bool(is_anom)}
        record['timestamp'] = _format_timestamp(index[i])
        records.append(record)
    return records

def _format_timestamp(value):
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return str(pd.to_datetime(value).isoformat())
    return str(value)

# Main function

def detect_anomalies(
    data: pd.DataFrame,
    threshold_factor: float = 3.0,
    train_split: float = 0.75,
    target_column: str = '',
    mode: str = 'auto',
    model_type: str = 'dense',  # 'dense' or 'lstm'
    window_size: int = 50,
    stride: int = 5,
    latent_dim: int = 8,
    epochs: int = 60
):
    if train_split <= 0 or train_split >= 1:
        raise ValueError('train_split must be between 0 and 1.')

    df, signal = _prepare_dataframe(data, target_column, mode)
    if len(signal) < 10:
        raise ValueError('Signal too short for anomaly detection. Provide at least 10 numeric samples.')

    # Split
    n = len(signal)
    train_end = max(1, int(n * train_split))
    remaining = signal[train_end:]
    val_size = max(1, len(remaining) // 2)
    train_signal = signal[:train_end]
    val_signal = remaining[:val_size]
    test_signal = remaining[val_size:]

    # Adjust window size for available segment lengths
    minimum_segment = min(len(train_signal), len(val_signal), len(test_signal))
    if minimum_segment < 2:
        raise ValueError('Not enough samples available after split for anomaly detection.')
    if minimum_segment < window_size:
        old_window = window_size
        window_size = max(5, minimum_segment)
        logger.warning(f'Adjusted window_size from {old_window} to {window_size} based on available data segments.')

    # Scale
    scaler = MinMaxScaler(feature_range=(-1, 1))
    train_scaled = scaler.fit_transform(train_signal.reshape(-1, 1)).ravel()
    val_scaled = scaler.transform(val_signal.reshape(-1, 1)).ravel()
    test_scaled = scaler.transform(test_signal.reshape(-1, 1)).ravel()

    # Build windows
    X_train = sliding_windows(train_scaled, window_size, stride)
    X_val = sliding_windows(val_scaled, window_size, stride)
    X_test = sliding_windows(test_scaled, window_size, stride)

    # Assume all train/val are normal for unsupervised
    X_train_normal = X_train  # In real data, we don't have labels, so assume all train is normal
    X_val_normal = X_val

    device = "cuda" if torch.cuda.is_available() else "cpu"
    logger.info(f"Using device: {device}")

    # Build model
    if model_type == "dense":
        model = DenseAutoencoder(input_dim=window_size, latent_dim=latent_dim)
    elif model_type == "lstm":
        model = LSTMAutoencoder(seq_len=window_size, latent_dim=latent_dim, hidden_dim=32)
        epochs = min(epochs, 40)  # LSTM converges faster
    else:
        raise ValueError("model_type must be 'dense' or 'lstm'")

    # Train
    loss_history = train_autoencoder(model, X_train_normal, epochs=epochs, device=device)

    # Calibrate threshold
    val_errors = reconstruction_errors(model, X_val_normal, device)
    threshold = calibrate_threshold(val_errors, k=threshold_factor)

    # Score test
    test_errors = reconstruction_errors(model, X_test, device)
    is_anomalies = test_errors > threshold

    # Prepare output
    test_index = df.index[train_end + val_size: train_end + val_size + len(test_signal)]
    # For windows, map back to time steps
    # Approximate: each window corresponds to the end of the window
    window_times = []
    for i in range(len(X_test)):
        start_idx = train_end + val_size + i * stride
        end_idx = start_idx + window_size
        window_times.append(df.index[end_idx - 1] if end_idx <= len(df) else df.index[-1])

    anomalies = _series_to_records(window_times, test_signal[len(test_signal)-len(X_test)*stride::stride][:len(X_test)], test_errors, is_anomalies, [target_column or df.select_dtypes(include=[np.number]).columns[0]])

    return {
        'threshold': threshold,
        'anomalies': anomalies,
        'loss_history': loss_history,
        'model_type': model_type
    }
