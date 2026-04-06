import pytest
import numpy as np
import pandas as pd
import torch
from model import detect_anomalies, DenseAutoencoder, LSTMAutoencoder, sliding_windows, reconstruction_errors

def test_sliding_windows():
    signal = np.arange(10)
    windows = sliding_windows(signal, window_size=3, stride=1)
    expected = np.array([[0,1,2], [1,2,3], [2,3,4], [3,4,5], [4,5,6], [5,6,7], [6,7,8], [7,8,9]])
    np.testing.assert_array_equal(windows, expected)

def test_detect_anomalies_basic():
    # Create synthetic data
    np.random.seed(42)
    dates = pd.date_range('2020-01-01', periods=200, freq='D')
    signal = np.sin(np.linspace(0, 4*np.pi, 200)) + 0.1 * np.random.randn(200)
    # Add anomaly
    signal[150] += 5.0
    df = pd.DataFrame({'Date': dates, 'value': signal})
    
    result = detect_anomalies(df, threshold_factor=2.0, train_split=0.7, window_size=20, epochs=10)
    
    assert 'threshold' in result
    assert 'anomalies' in result
    assert 'loss_history' in result
    assert 'model_type' in result
    assert isinstance(result['anomalies'], list)

def test_dense_autoencoder():
    model = DenseAutoencoder(input_dim=10, latent_dim=5)
    x = torch.randn(5, 10)
    out = model(x)
    assert out.shape == x.shape

def test_lstm_autoencoder():
    model = LSTMAutoencoder(seq_len=10, latent_dim=5)
    x = torch.randn(5, 10)
    out = model(x)
    assert out.shape == x.shape

def test_reconstruction_errors():
    model = DenseAutoencoder(input_dim=10, latent_dim=5)
    X = np.random.randn(5, 10)
    errors = reconstruction_errors(model, X)
    assert errors.shape == (5,)

if __name__ == "__main__":
    pytest.main([__file__])