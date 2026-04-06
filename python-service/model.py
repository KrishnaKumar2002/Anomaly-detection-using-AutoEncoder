import logging
from typing import List, Optional
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.optimizers import Adam

logger = logging.getLogger(__name__)

def _prepare_dataframe(data: pd.DataFrame, target_column: str, mode: str) -> pd.DataFrame:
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
        numeric_df = numeric_df[[target_column]]
    elif mode == 'multivariate':
        if target_column:
            if target_column not in numeric_df.columns:
                raise ValueError(f'Target column {target_column} does not exist.')
            numeric_df = numeric_df[[target_column]]
    else:
        if target_column and target_column in numeric_df.columns:
            numeric_df = numeric_df[[target_column]]

    return numeric_df


def _build_autoencoder(input_dim: int) -> Sequential:
    encoding_dim = max(1, input_dim // 2)
    model = Sequential([
        Dense(encoding_dim, activation='relu', input_shape=(input_dim,)),
        Dense(input_dim, activation='linear')
    ])
    model.compile(optimizer=Adam(learning_rate=0.001), loss='mse')
    return model


def _series_to_records(index, values, columns):
    records = []
    for i, row in enumerate(values):
        record = {columns[j]: float(row[j]) for j in range(len(columns))}
        record['timestamp'] = _format_timestamp(index[i])
        records.append(record)
    return records


def _format_timestamp(value):
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return str(pd.to_datetime(value).isoformat())
    return str(value)


def detect_anomalies(
    data: pd.DataFrame,
    threshold_factor: float = 3.0,
    train_split: float = 0.75,
    target_column: str = '',
    mode: str = 'auto'
):
    if train_split <= 0 or train_split >= 1:
        raise ValueError('train_split must be between 0 and 1.')

    feature_df = _prepare_dataframe(data, target_column, mode)
    if feature_df.empty:
        raise ValueError('No usable numeric data detected after preprocessing.')

    train_size = max(1, int(len(feature_df) * train_split))
    train_df = feature_df.iloc[:train_size]
    test_df = feature_df.iloc[train_size:]

    if test_df.empty:
        raise ValueError('Insufficient samples for testing. Use a smaller train_split or provide more rows.')

    scaler = StandardScaler()
    X_train = scaler.fit_transform(train_df)
    X_test = scaler.transform(test_df)

    model = _build_autoencoder(X_train.shape[1])
    model.fit(X_train, X_train, epochs=50, batch_size=32, shuffle=True, validation_split=0.1, verbose=0)

    train_pred = model.predict(X_train, verbose=0)
    test_pred = model.predict(X_test, verbose=0)

    train_errors = np.mean(np.abs(X_train - train_pred), axis=1)
    test_errors = np.mean(np.abs(X_test - test_pred), axis=1)
    threshold = float(np.mean(train_errors) + threshold_factor * np.std(train_errors))

    anomaly_mask = test_errors > threshold
    anomaly_indices = test_df.index[anomaly_mask]
    anomaly_scores = test_errors[anomaly_mask]

    reconstructed = scaler.inverse_transform(test_pred)
    original_test = scaler.inverse_transform(X_test)

    anomaly_records = []
    for idx, score, original, predicted in zip(anomaly_indices, anomaly_scores, original_test[anomaly_mask], reconstructed[anomaly_mask]):
        anomaly_records.append({
            'timestamp': _format_timestamp(idx),
            'score': float(score),
            'actual': {col: float(val) for col, val in zip(feature_df.columns, original)},
            'reconstruction': {col: float(val) for col, val in zip(feature_df.columns, predicted)}
        })

    result = {
        'mode': mode if mode in ['univariate', 'multivariate'] else 'auto',
        'features': feature_df.columns.tolist(),
        'threshold': threshold,
        'trainSamples': len(train_df),
        'testSamples': len(test_df),
        'anomalyCount': len(anomaly_records),
        'anomalies': anomaly_records,
        'summary': {
            'meanTrainError': float(np.mean(train_errors)),
            'stdTrainError': float(np.std(train_errors)),
            'maxTestError': float(np.max(test_errors)),
            'minTestError': float(np.min(test_errors))
        }
    }
    return result
